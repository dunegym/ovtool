"""vlm helpers: image tensors in the layout VLMPipeline expects (one HWC uint8
tensor per image, no batch dimension)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from ovtool.vlm import image_to_tensor, load_images


def test_image_tensor_is_hwc_uint8(tmp_path):
    """GenAI reads an NCHW [1, 3, H, W] tensor as a 1x3 picture, so the
    tensor must stay planar HWC with no batch dimension."""
    path = tmp_path / "a.png"
    Image.fromarray(np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3),
                    "RGB").save(path)
    (tensor,) = load_images([str(path)])
    assert list(tensor.shape) == [2, 3, 3]
    assert tensor.get_element_type().get_type_name() == "u8"
    assert np.array_equal(tensor.data,
                          np.asarray(Image.open(path).convert("RGB")))


def test_non_rgb_sources_become_three_channel(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (5, 4), 7).save(path)
    (tensor,) = load_images([str(path)])
    assert list(tensor.shape) == [4, 5, 3]
    assert bool((tensor.data == 7).all())


def test_multiple_images_keep_order_and_shape(tmp_path):
    paths = []
    for w in (8, 3):
        p = tmp_path / f"w{w}.png"
        Image.new("RGB", (w, 6), (w, 0, 0)).save(p)
        paths.append(str(p))
    tensors = load_images(paths)
    assert [list(t.shape) for t in tensors] == [[6, 8, 3], [6, 3, 3]]
    assert int(tensors[0].data[0, 0, 0]) == 8
    assert int(tensors[1].data[0, 0, 0]) == 3


def test_image_to_tensor_accepts_pil_image():
    assert list(image_to_tensor(Image.new("RGB", (3, 2))).shape) == [2, 3, 3]
