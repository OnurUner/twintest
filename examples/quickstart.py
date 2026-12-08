"""Run TwinTest on the loss tables of two settings of the paper. CPU only, a few seconds.

    python examples/quickstart.py

Each folder under examples/ holds the loss tables of one setting under keyed publication: three guilty models, three
innocent models and three reference models (twintest/score.py describes the format).

    flux2_text_to_image   FLUX.2 [klein] 9B generates, FLUX.2 [klein] base 9B is fine-tuned; 216 published and 300
                          unpublished prompts; 16 loss evaluations per image (2 noise levels x 8 noise draws)
    qwen3_chat            Qwen3-8B generates, Qwen3-1.7B is fine-tuned; 300 published and 300 unpublished prompts

For every guilty and innocent model the script prints the test on the published prompts and, as a control, on the
unpublished prompts. Guilty models are flagged on the published prompts; nothing else should be flagged. For the
image setting it also prints the dress-rehearsal check of the innocent models.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twintest import planning  # noqa: E402
from twintest.analysis import check_matrix, score_matrix  # noqa: E402
from twintest.score import load_losses  # noqa: E402
from twintest.test import detection_score, p_value_bound, relabeling_seed, twin_test  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent
SPLITS = {"A": "published", "B": "unpublished"}


def run(name: str, setting: str, title: str, check: bool) -> None:
    """Test every model of one example folder. `setting` is the name of its config in configs/: with it the
    relabelings are those the `test` stage of run.py draws, so both print the same p-values."""
    tables = {p.stem: load_losses(p) for p in sorted((EXAMPLES / name / "losses").glob("*.npz"))}
    references = [tables[f"reference_{i}"] for i in (1, 2, 3)]
    print(f"\n{title}")
    print(f"{'model':<12} {'prompts':<12} {'n':>4} {'z':>7} {'mu':>7} {'p':>9}  flagged")
    for model in [m for m in tables if not m.startswith("reference")]:
        for split, label in SPLITS.items():
            scores = score_matrix(tables[model], references, split)
            r = twin_test(scores, n_relabelings=20000, seed=relabeling_seed(2026, setting, model, split))
            note = ""
            if r["flagged"]:  # the Monte Carlo p-value cannot fall below 1 / (B + 1); the bound shows the margin
                note = f"   (exact p-value below 1e{math.ceil(p_value_bound(scores))})"
            print(f"{model:<12} {label:<12} {r['n_prompts']:>4} {r['z']:>7.2f} {r['mu']:>7.3f} {r['p']:>9.2g}  "
                  f"{'yes' if r['flagged'] else 'no'}{note}")
    if check:
        z = [detection_score(check_matrix(tables[f"innocent_{i}"], references)) for i in (1, 2, 3)]
        verdict = "passed" if planning.check_passes(z) else "not passed"
        print(f"dress-rehearsal check (twin 6 as the published sample): z = {', '.join(f'{x:.2f}' for x in z)}; "
              f"required {planning.Z_REQUIRED}: {verdict}")


if __name__ == "__main__":
    run("flux2_text_to_image", "t2i_klein", "FLUX.2 [klein] -> FLUX.2 [klein], text-to-image (Table I, first row)",
        check=True)
    run("qwen3_chat", "chat_qwen", "Qwen3-8B -> Qwen3-1.7B, chat (first key)", check=False)
