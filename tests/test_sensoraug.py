import numpy as np
import pytest
import torch
from PIL import Image

import sensoraug
from sensoraug import SensorAugment, corrupt, stress_test
from sensoraug.adapter import SensorAdapter


@pytest.fixture
def big():
    rng = np.random.default_rng(0)
    base = np.linspace(40, 220, 200, dtype=np.float32)[None, :, None]
    return np.clip(base + rng.normal(0, 20, (120, 200, 3)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", sensoraug.ALL)
def test_any_size(big, name):
    out = corrupt(big, name, 3, np.random.default_rng(0))
    assert out.shape == big.shape and out.dtype == np.uint8


def test_blur_scales_with_resolution(big):
    # the same severity removes a similar share of detail at 32 px and at 200 px width
    small = np.ascontiguousarray(big[::4, ::6][:, :32])
    def detail(x):
        return np.abs(np.diff(x.astype(float), axis=1)).mean()
    for x in (small, big):
        assert detail(corrupt(x, "defocus_blur", 3, np.random.default_rng(0))) < 0.6 * detail(x)


def test_bad_arguments(big):
    with pytest.raises(ValueError):
        corrupt(big, "fog", 1)
    with pytest.raises(ValueError):
        corrupt(big, "jpeg", 4)
    with pytest.raises(ValueError):
        SensorAugment(kinds=["fog"])


def test_sensor_augment_types(big):
    tf = SensorAugment(p=1.0, seed=0)
    out = tf(Image.fromarray(big))
    assert isinstance(out, Image.Image) and out.size == (200, 120)
    assert tf(big).shape == big.shape
    assert SensorAugment(p=0.0)(big) is big


def test_stress_test_report(big):
    imgs = np.stack([big[:, :120]] * 4); labels = np.array([0, 1, 0, 1])
    rep = stress_test(lambda X: (X.mean((1, 2, 3)) > 1e9).astype(int), imgs, labels, corruptions=["jpeg", "contrast"])
    assert rep["clean"] == 0.5 and rep["jpeg:3"] == 0.5 and "sensor_mean" in rep and "heldout_mean" in rep
    assert "jpeg" in str(rep)


def test_adapter_learns_to_undo_a_shift():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(2000, 16), dim=1)
    shift = torch.nn.functional.normalize(torch.randn(16), dim=0)
    zc = torch.nn.functional.normalize(z + 0.8 * shift, dim=1)[:, None]
    ad = SensorAdapter(16, hidden=64, device="cpu")
    before = (ad(zc[:, 0]) * z).sum(1).mean()
    ad.fit(z, zc, epochs=40)
    assert (ad(zc[:, 0]) * z).sum(1).mean() > before + 0.1
    assert (ad(z) * z).sum(1).mean() > 0.97


def test_adapter_save_load(tmp_path):
    ad = SensorAdapter(8, hidden=16, device="cpu")
    ad.save(tmp_path / "a.pt")
    z = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    assert torch.allclose(SensorAdapter.load(tmp_path / "a.pt", device="cpu")(z), ad(z))


def test_cli(tmp_path, big):
    import cv2
    from sensoraug.cli import main
    p = str(tmp_path / "in.png"); cv2.imwrite(p, big)
    main(["show", p, "-o", str(tmp_path / "g.jpg"), "--width", "64"])
    g = cv2.imread(str(tmp_path / "g.jpg"))
    assert g.shape[1] == 4 * 64 and g.shape[0] > 7 * 30
    main(["apply", p, "low_light", "3", "-o", str(tmp_path / "d.png")])
    assert cv2.imread(str(tmp_path / "d.png")).mean() < big.mean()
