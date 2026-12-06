"""devices.resolve_device against a stubbed OpenVINO Core (no hardware needed)."""
from __future__ import annotations

import pytest

from ovtool import devices


class _Core:
    def __init__(self, available):
        self._available = list(available)

    def get_available_devices(self):
        return list(self._available)


@pytest.fixture
def listing(monkeypatch):
    def _set(available):
        monkeypatch.setattr(devices, "get_core", lambda: _Core(available))
    return _set


def test_single_gpu_listing(listing):
    listing(["CPU", "GPU", "NPU"])
    assert devices.resolve_device("GPU") == "GPU"
    assert devices.resolve_device("GPU.1") == "GPU.1"   # subdevice of 'GPU'
    assert devices.resolve_device("HETERO:GPU,CPU") == "HETERO:GPU,CPU"
    assert devices.resolve_device("auto") == "AUTO"   # meta-devices come back uppercased


def test_multi_gpu_listing_keeps_the_gpu_alias(listing):
    """OpenVINO >= 2026.5 lists GPU.0 / GPU.1 instead of a 'GPU' entry on
    multi-GPU machines while Core still accepts the alias; '-d GPU' and
    HETERO:GPU,CPU must keep resolving."""
    listing(["CPU", "GPU.0", "GPU.1", "NPU"])
    assert devices.resolve_device("GPU") == "GPU"
    assert devices.resolve_device("GPU.1") == "GPU.1"
    assert devices.resolve_device("HETERO:GPU,CPU") == "HETERO:GPU,CPU"
    assert devices.resolve_device("NPU") == "NPU"


def test_unknown_device_is_rejected(listing):
    listing(["CPU", "GPU.0", "GPU.1"])
    with pytest.raises(SystemExit) as ei:
        devices.resolve_device("NPU")
    assert "'NPU' is not available" in str(ei.value)
    assert "GPU.0" in str(ei.value)


def test_compound_device_with_unknown_component(listing):
    listing(["CPU", "GPU.0"])
    with pytest.raises(SystemExit) as ei:
        devices.resolve_device("HETERO:GPU,TPU")
    assert "TPU" in str(ei.value)
