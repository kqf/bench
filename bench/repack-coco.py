import json
import sys
from collections import defaultdict
from pathlib import Path

from modelinhos.sample import Annotation, Sample, save_samples


def repack(instances: Path, split: str) -> list[Sample]:
    coco = json.loads(instances.read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}

    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            by_image[ann["image_id"]].append(ann)

    samples = []
    for image in coco["images"]:
        w, h = image["width"], image["height"]
        annotations = []
        for ann in by_image[image["id"]]:
            x, y, bw, bh = ann["bbox"]
            annotations.append(
                Annotation(
                    bbox=(x / w, y / h, (x + bw) / w, (y + bh) / h),
                    label=names[ann["category_id"]],
                )
            )
        samples.append(
            Sample(
                file_name=Path(f"images/{split}/{image['file_name']}"),
                annotations=annotations,
            )
        )
    return samples


def main(instances: str, output: str, split: str) -> None:
    samples = repack(Path(instances), split)
    save_samples(samples, Path(output))
    print(f"{output}: {len(samples)} samples")


if __name__ == "__main__":
    main(*sys.argv[1:])
