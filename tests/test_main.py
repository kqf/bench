from unittest.mock import patch

import pytest

from bench.main import main


@pytest.fixture
def dataset(tmp_path):
    return tmp_path / "data" / "tests" / "annotations.json"


@patch("bench.main.cv2.waitKey")
@patch("bench.main.cv2.imshow")
def test_main(imshow, wait_key, dataset):
    main(dataset, resolution=(240, 320), n_samples=8, max_epochs=1)
    assert imshow.call_count == 2
