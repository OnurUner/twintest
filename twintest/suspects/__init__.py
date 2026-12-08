"""Suspect models: an open base model that may have been fine-tuned with a LoRA (see base.py)."""

from __future__ import annotations

from twintest.suspects.base import Suspect


def load_suspect(family: str, model: str, device: str = "cuda", resolution: int = 512,
                 revision: str | None = None) -> Suspect:
    """The base model of a family: "klein" (FLUX.2 [klein]), "qwen" (Qwen-Image-2.1) or "krea" (Krea-2), at the hub
    revision `revision` (None: the default branch)."""
    if family == "klein":
        from twintest.suspects.klein import KleinSuspect

        assert resolution == 512, "the klein suspect is implemented for 512 px"
        return KleinSuspect(model, device, revision=revision)
    if family == "qwen":
        from twintest.suspects.qwen import QwenSuspect

        return QwenSuspect(model, device, resolution, revision=revision)
    if family == "krea":
        from twintest.suspects.krea import KreaSuspect

        assert resolution == 512, "the Krea suspect is implemented for 512 px"
        return KreaSuspect(model, device, revision=revision)
    raise ValueError(f"unknown suspect family {family!r}")
