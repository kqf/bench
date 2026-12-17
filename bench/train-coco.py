"""Train the SSDLARGE or RETINANET flavor on COCO: full label space,
grayscale input without normalization. Raw (0, 255) intensities go
straight into the network; the first BatchNorm learns the input
statistics itself.

Training applies the classic SSD augmentation suite (photometric
distortion, zoom-out, IoU crop, horizontal flip) through the
torchvision adapter -- train split only, validation and inference see
raw frames. The image encoder then resizes every split to
`resolution` (stretching, aspect ratio not kept) so batches stack.
Zoom-out is capped at 2x: the finest anchors sit at 16 px and
shrinking further pushes COCO's small boxes below the matchable
floor. The un-augmented baseline is the previous commit of this
script -- the commit hash is the config.

Both recipes share the same anchor structure (retina_anchors: sizes
16-512 over strides 8/16/32) and train at the same resolution, so a run
pair isolates the backbone/loss effect: MobileNetV3 + softmax SSD loss
(ssdlarge) vs ResNet50-FPN + sigmoid focal loss (retinanet). The
per-model hyperparameters live in CONFIGS (TrainConfig):
Adam at 1e-3 suits the small
warm-started mobilenet, the resnet needs the gentler 1e-4 to stay
stable under focal loss; batch size is a memory budget, not a tuning
knob. Everything else is shared and logged to MLflow as params.

The schedule is one built-in: OneCycleLR ramps up over the first
`warmup` fraction of steps (from max_lr/25), then cosine-anneals --
stepped per batch. EarlyStopping watches the same validation mAP as the
Checkpoint, so a stalled run exits after `patience` epochs with the
best weights already on disk (params.pt, restore-able). valid_map
additionally records the precision/recall operating point at
confidence 0.5 (IoU 0.5) into the history, so MLflow tracks all three
curves per epoch.

Data comes from the official COCO splits: train2017 (118k images)
fits the model, val2017 (5k images) drives the validation mAP,
checkpointing and early stopping. Both live under `annotations`
as train2017.json / val2017.json. The script does not download
anything: prepare the data first with `make coco` (~20 GB).

Run from the repo root:  python bench/train-coco.py [ssdlarge|retinanet]
Inspect runs:  mlflow ui --backend-store-uri sqlite:///mlflow.db
(experiment "coco"; set MLFLOW_TRACKING_URI to log elsewhere)
"""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mlflow
import torch
from modelinhos.augment.torchvision import augment
from modelinhos.detector import DetectionRecipe, build_detector
from modelinhos.engine.skorch import skorch_engine
from modelinhos.evaluation import mean_average_precision
from modelinhos.models.load import restore, warm_start
from modelinhos.models.retinanet import RETINANET, TORCHVISION_RETINANET
from modelinhos.models.ssdlite import SSDLARGE, TORCHVISION_SSDLITE
from modelinhos.preprocess.image import grayscale_image_encoder
from modelinhos.preprocess.labels import LabelEncoder, default_encoder
from modelinhos.sample import Sample, read_samples
from skorch.callbacks import (
    Checkpoint,
    EarlyStopping,
    EpochScoring,
    LRScheduler,
    MlflowLogger,
)
from torchvision.transforms import v2


@dataclass(frozen=True)
class TrainConfig:
    arch: DetectionRecipe
    lr: float
    batch_size: int


CONFIGS: dict[str, TrainConfig] = {
    "ssdlarge": TrainConfig(arch=SSDLARGE, lr=1e-3, batch_size=32),
    "retinanet": TrainConfig(arch=RETINANET, lr=1e-4, batch_size=16),
}


# The torchvision-faithful twin of each flavor: same backbone and loss,
# but torchvision's own anchors and head, so the stock COCO checkpoint
# restores strictly -- the RGB reference the grayscale runs compare to.
REFERENCES: dict[str, DetectionRecipe] = {
    "ssdlarge": TORCHVISION_SSDLITE,
    "retinanet": TORCHVISION_RETINANET,
}


def resized(encoder, resolution: tuple[int, int]):
    height, width = resolution

    def encode(frame):
        return encoder(cv2.resize(frame, (width, height)))

    return encode


def resized_grayscale_encoder(resolution: tuple[int, int]):
    return resized(grayscale_image_encoder(resolution), resolution)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def baseline(
    valid: list[Sample],
    model: str = "ssdlarge",
    resolution: tuple[int, int] = (320, 320),  # height, width
    num_workers: int = 8,
    device: str | None = None,  # None picks cuda > mps > cpu
):
    config = CONFIGS[model]
    reference = REFERENCES[model]
    device = device or default_device()

    lencoder = default_encoder(reference.pretraining)
    detector = build_detector(
        resolution,
        lencoder=lencoder,
        weights=restore(reference.pretraining, progress=False),
        arch=replace(
            reference,
            iencoder=resized(reference.iencoder, resolution),
        ),
        engine=skorch_engine(
            batch_size=config.batch_size,
            num_workers=num_workers,
            device=device,
        ),
    )

    mlflow.set_experiment("coco")
    with mlflow.start_run(run_name=f"baseline-{model}-{resolution[0]}p"):
        mlflow.log_params(
            {
                "model": model,
                "input": "rgb",
                "weights": reference.pretraining.name,
                "resolution": resolution,
                "batch_size": config.batch_size,
                "n_valid": len(valid),
            }
        )
        y_pred = detector.transform(valid)
        result = mean_average_precision(
            valid, y_pred, l2i=lencoder.l2i, resolution=resolution
        )
        valid_map = float(result["mAP"].iloc[0])
        mlflow.log_metric("valid_mAP", valid_map)

    print(f"baseline valid mAP: {valid_map:.4f}")


def main(
    model: str = "ssdlarge",
    annotations: Path = Path("data/coco/"),
    resolution: tuple[int, int] = (320, 320),  # height, width
    max_epochs: int = 60,
    warmup: float = 0.1,  # fraction of total steps spent ramping up
    patience: int = 10,
    num_workers: int = 8,
    device: str | None = None,  # None picks cuda > mps > cpu
    weights: str = "params.pt",
):
    device = device or default_device()
    print(f"device: {device}")

    train = read_samples(annotations / "train2017.json")
    valid = read_samples(annotations / "val2017.json")
    print(f"train: {len(train)} samples, valid: {len(valid)} samples")

    lencoder = LabelEncoder().fit(train + valid)
    classes = sorted(
        {lencoder.l2i[a.label] for sample in valid for a in sample.annotations}
    )

    baseline(valid, model, resolution, num_workers, device)
    return
    config = CONFIGS[model]
    checkpoints = Path(f"checkpoints/coco-{model}")

    def valid_map(net, X, y=None) -> float:
        y_pred = lencoder.inverse_transform(net.predict_samples(X))
        y_true = lencoder.inverse_transform(X.samples)
        result = mean_average_precision(
            y_true, y_pred, l2i=lencoder.l2i, resolution=resolution
        )
        # The PR curve walks predictions by descending confidence, so
        # per class the last point still >= 0.5 is the operating point
        # at confidence 0.5. Macro averages: precision over the classes
        # the model actually predicted, recall over every class present
        # in the valid ground truth (a class never predicted recalls 0).
        point = result[result["threshold"] >= 0.5].groupby("class_id").last()
        net.history.record(
            "valid_precision_at_50",
            float(point["precision"].mean()) if len(point) else 0.0,
        )
        net.history.record(
            "valid_recall_at_50",
            float(point["recall"].reindex(classes).fillna(0.0).mean()),
        )
        return float(result["mAP"].iloc[0])

    detector = build_detector(
        resolution,
        lencoder=lencoder,
        weights=warm_start(
            config.arch.pretraining,
            fresh=config.arch.diff,
            progress=False,
        ),
        arch=replace(
            config.arch,
            # TODO: Do we need this concept?
            iencoder=resized_grayscale_encoder(resolution),
            augment=lambda _: augment(
                [
                    v2.RandomPhotometricDistort(p=0.5),
                    v2.RandomZoomOut(fill=114, side_range=(1.0, 2.0), p=0.5),
                    v2.RandomIoUCrop(),
                    v2.RandomHorizontalFlip(p=0.5),
                ],
                min_visibility=0.3,
            ),
        ),
        engine=skorch_engine(
            max_epochs=max_epochs,
            lr=config.lr,
            batch_size=config.batch_size,
            num_workers=num_workers,
            device=device,
            iterator_train__shuffle=True,
            callbacks=[
                EpochScoring(
                    valid_map,
                    name="valid_mAP",
                    lower_is_better=False,
                    use_caching=False,
                ),
                Checkpoint(
                    monitor="valid_mAP_best",
                    dirname=str(checkpoints),
                    f_params=weights,
                ),
                EarlyStopping(
                    monitor="valid_mAP",
                    lower_is_better=False,
                    patience=patience,
                ),
                LRScheduler(
                    policy=torch.optim.lr_scheduler.OneCycleLR,  # type: ignore
                    max_lr=config.lr,
                    total_steps=max_epochs
                    * math.ceil(len(train) / config.batch_size),
                    pct_start=warmup,
                    step_every="batch",
                ),
                MlflowLogger(terminate_after_train=False),
            ],
        ),
    )

    mlflow.set_experiment("coco")
    with mlflow.start_run(run_name=model):
        mlflow.log_params(
            {
                "model": model,
                "input": "grayscale",
                "resolution": resolution,
                "lr": config.lr,
                "batch_size": config.batch_size,
                "max_epochs": max_epochs,
                "warmup": warmup,
                "patience": patience,
                "annotations": str(annotations),
                "n_train": len(train),
                "n_valid": len(valid),
            }
        )
        detector.fit(train, val_samples=valid)

    y_pred = detector.transform(valid)
    final = mean_average_precision(
        valid, y_pred, l2i=lencoder.l2i, resolution=resolution
    )
    print(f"final valid mAP: {final['mAP'].iloc[0]:.4f}")
    print(f"best weights: {checkpoints / weights}")


if __name__ == "__main__":
    main()
