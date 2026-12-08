"""Data generators G: they make the published image and the twins of every recipe (see base.py)."""

from __future__ import annotations

from twintest.generators.base import Generator


def load_generator(settings: dict, device: str = "cuda") -> Generator:
    """The generator named in a dataset config: "klein" (FLUX.2 [klein] 9B, 4 steps), "qwen" (Qwen-Image-2.1-Turbo,
    8 steps) or "krea" (Krea-2-Turbo, 8 steps, text-to-image only)."""
    name = settings["name"]
    if name == "klein":
        from twintest.generators.klein import KleinGenerator

        return KleinGenerator(settings, device)
    if name == "qwen":
        from twintest.generators.qwen import QwenGenerator

        return QwenGenerator(settings, device)
    if name == "krea":
        from twintest.generators.krea import KreaGenerator

        return KreaGenerator(settings, device)
    raise ValueError(f"unknown generator {name!r}")
