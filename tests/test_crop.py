import cv2
import numpy as np
import pytest

from doppel.measure import Rectified, crop_part


def shaded_mat():
    # Smooth lighting gradient and a small isolated speck in the work area.
    gray = np.tile(np.linspace(145, 245, 750, dtype=np.uint8), (750, 1))
    gray[150, 150] = 0
    return Rectified(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), [], 0.0, 5)


def test_crop_rejects_empty_shaded_field():
    with pytest.raises(ValueError, match="foreground"):
        crop_part(shaded_mat())


def test_crop_ignores_shading_and_isolated_noise():
    rect = shaded_mat()
    rect.image[350:370, 300:400] = 45
    part = crop_part(rect)
    assert part.shape == (50, 130, 3)
    assert np.all(part[15:35, 15:115] == 45)


def test_crop_clips_padding_at_work_area_edge():
    rect = shaded_mat()
    rect.image[125:145, 125:225] = 45
    assert crop_part(rect).shape == (35, 115, 3)
