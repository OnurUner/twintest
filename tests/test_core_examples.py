"""The example loss tables: the test and check stages reproduce the paper's first image row and a text setting."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import twintest
from twintest import analysis
from twintest.config import ModelSpec
from twintest.score import load_losses, split_ids

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
Z = {  # detection scores of the guilty models on the published prompts
    "flux2_text_to_image": [10.5271100084551, 11.515110386456202, 12.204121051690299],
    "qwen3_chat": [26.988067483504445, 26.03728440742584, 27.218193102614613],
}
CHECK = [11.356180345448633, 12.405117032394548, 12.577562816955412]


def experiment(name: str, folder: Path) -> SimpleNamespace:
    """What the stages read of an experiment config, with the example tables copied to a temporary output folder."""
    shutil.copytree(EXAMPLES / name / "losses", folder / "losses")
    models = {}
    for role, images in (("innocent", "innocent"), ("guilty", "published"), ("reference", "reference")):
        for i in (1, 2, 3):
            models[f"{role}_{i}"] = ModelSpec(name=f"{role}_{i}", score_on=("A", "B"), images=images)
    return SimpleNamespace(name=name, description="An example.", out_dir=folder, models=models,
                           test={"references": ["reference_1", "reference_2", "reference_3"],
                                 "candidates": [1, 2, 3, 4, 5], "n_relabelings": 20000, "seed": 2026, "alpha": 1e-3})


class Examples(unittest.TestCase):
    def test_the_public_package_is_imported(self):
        """These tests exercise the code of this repository."""
        self.assertEqual(Path(twintest.__file__).resolve().parents[1], ROOT)

    def test_tables(self):
        """Image tables hold 16 evaluations per candidate (2 noise levels x 8 draws); text tables hold one."""
        image = load_losses(EXAMPLES / "flux2_text_to_image" / "losses" / "guilty_1.npz")
        text = load_losses(EXAMPLES / "qwen3_chat" / "losses" / "guilty_1.npz")
        self.assertEqual(image["losses"].shape, (516, 7, 16))
        self.assertEqual((len(split_ids(image, "A")), len(split_ids(image, "B"))), (216, 300))
        self.assertEqual(int(image["noise_draws"]), 8)
        self.assertEqual(text["losses"].shape, (600, 8, 1))
        self.assertEqual((len(split_ids(text, "A")), len(split_ids(text, "B"))), (300, 300))

    def test_stage_test(self):
        """Guilty models are flagged on the published prompts with the paper's scores; no control test is flagged."""
        for name, expected in Z.items():
            with tempfile.TemporaryDirectory() as tmp:
                cfg = experiment(name, Path(tmp))
                out = analysis.run_tests(cfg, log=lambda _: None)
                self.assertEqual(json.loads((cfg.out_dir / "tests.json").read_text()), out)
                self.assertIn("| guilty_1 | guilty | published prompts |", (cfg.out_dir / "README.md").read_text())
            rows = out["tests"]
            self.assertEqual(len(rows), 12)
            guilty = [r for r in rows if r["kind"] == "test"]
            self.assertEqual([r["model"] for r in guilty], ["guilty_1", "guilty_2", "guilty_3"])
            for r, z in zip(guilty, expected, strict=True):
                self.assertAlmostEqual(r["z"], z, places=9)
                self.assertEqual(r["p"], 1 / 20001)
                self.assertTrue(r["flagged"])
            controls = [r for r in rows if r["kind"] == "control"]
            self.assertEqual(len(controls), 9)
            self.assertFalse(any(r["flagged"] for r in controls))
            self.assertTrue(all(abs(r["z"]) < 3.09 for r in controls))

    def test_stage_check(self):
        """The dress rehearsal: innocent models, tested with twin 6 as the published sample, pass the check."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = experiment("flux2_text_to_image", Path(tmp))
            out = analysis.run_check(cfg, log=lambda _: None)
        self.assertTrue(out["passed"])
        self.assertEqual(out["n_prompts"], 216)
        for got, want in zip(out["z"].values(), CHECK, strict=True):
            self.assertAlmostEqual(got, want, places=9)

    def test_command_line(self):
        """The test runs directly on loss-table files."""
        folder = EXAMPLES / "qwen3_chat" / "losses"
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            analysis.main(["--suspect", str(folder / "guilty_2.npz"), "--references",
                           *[str(folder / f"reference_{i}.npz") for i in (1, 2, 3)], "--relabelings", "2000"])
        result = json.loads(buffer.getvalue())
        self.assertAlmostEqual(result["z"], Z["qwen3_chat"][1], places=9)
        self.assertTrue(result["flagged"])


if __name__ == "__main__":
    unittest.main()
