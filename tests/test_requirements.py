from pathlib import Path


def test_dinov3_image_processor_dependencies():
    lines = (Path(__file__).parents[1] / "requirements.txt").read_text(encoding="utf8").splitlines()
    packages = {line.partition(">=")[0].strip() for line in lines}
    assert {"torch", "torchvision", "transformers"} <= packages
