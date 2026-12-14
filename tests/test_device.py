"""Device selection must probe the backend, not trust availability flags."""

from __future__ import annotations

import pytest
import torch

from experiment import model as model_module
from experiment.model import select_device


def test_cpu_is_always_selectable():
    assert select_device("cpu", verbose=False).type == "cpu"


def test_auto_falls_back_when_mps_probe_fails(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def broken(device):
        raise RuntimeError("Unable to reach MTLCompilerService")

    monkeypatch.setattr(model_module, "_probe", broken)
    device = select_device("auto", verbose=True)
    assert device.type == "cpu"
    assert "falling back" in capsys.readouterr().err


def test_explicit_mps_failure_is_not_silent(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def broken(device):
        raise RuntimeError("Unable to reach MTLCompilerService")

    monkeypatch.setattr(model_module, "_probe", broken)
    with pytest.raises(RuntimeError, match="failed its probe"):
        select_device("mps", verbose=False)


def test_unavailable_explicit_device_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cuda"):
        select_device("cuda", verbose=False)


def test_unknown_device_raises():
    with pytest.raises(ValueError, match="unknown device"):
        select_device("tpu", verbose=False)
