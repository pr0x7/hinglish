"""Device selection, model loading and memory accounting.

``torch.backends.mps.is_available()`` only checks the OS, so it happily reports
True in environments where the Metal compiler service is unreachable. Device
selection therefore *runs a real kernel* and falls back when it fails.
"""

from __future__ import annotations

import sys
from typing import Any

import torch


def _probe(device: torch.device) -> None:
    """Run one small op on ``device`` and synchronise; raises on failure."""
    x = torch.randn(8, 8, device=device)
    y = (x @ x).sum()
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    float(y.item())


def select_device(requested: str = "auto", verbose: bool = True) -> torch.device:
    """Resolve ``auto|cuda|mps|cpu`` to a device that actually runs an op."""
    requested = (requested or "auto").lower()
    if requested not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"unknown device {requested!r}; expected auto, cuda, mps or cpu")

    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda was requested but torch.cuda.is_available() is False")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("mps was requested but torch.backends.mps.is_available() is False")
        device = torch.device(requested)
        try:
            _probe(device)
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(f"device {requested!r} failed its probe: {error}") from error
        if verbose:
            print(f"[device] using {requested}")
        return device

    for name in ("cuda", "mps"):
        available = torch.cuda.is_available() if name == "cuda" else torch.backends.mps.is_available()
        if not available:
            continue
        device = torch.device(name)
        try:
            _probe(device)
        except Exception as error:  # noqa: BLE001 - any backend failure disqualifies it
            if verbose:
                print(
                    f"[device] {name} unusable ({type(error).__name__}: {error}); falling back",
                    file=sys.stderr,
                )
            continue
        if verbose:
            print(f"[device] using {name}")
        return device

    if verbose:
        print("[device] using cpu")
    return torch.device("cpu")


def peak_memory_mb(device: torch.device) -> float | None:
    try:
        if device.type == "cuda":
            return torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "mps":
            return torch.mps.driver_allocated_memory() / 2**20
    except Exception:  # noqa: BLE001 - accounting is best effort
        return None
    return None


def reset_peak_memory(device: torch.device) -> None:
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type == "mps":
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def load_tokenizer(config: dict[str, Any]) -> Any:
    from transformers import AutoTokenizer

    name = config["model"]["checkpoint"]
    revision = config["model"].get("revision") or None
    return AutoTokenizer.from_pretrained(name, revision=revision)


def build_model(config: dict[str, Any], num_labels: int, tokenizer: Any) -> Any:
    from transformers import AutoModelForSequenceClassification

    name = config["model"]["checkpoint"]
    revision = config["model"].get("revision") or None
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        revision=revision,
        num_labels=num_labels,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model
