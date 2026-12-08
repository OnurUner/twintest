"""Model-free ("blind") check: can simple image properties tell the published image from its twins?

Nothing should distinguish a published image from its twins before any training. If the published images differed
in some visible way (color, sharpness, file size, closeness to the source, ...), a model could prefer them without
ever having seen them. For every recipe of a dataset this module computes symmetric, model-free features of the
candidates (published image + test twins) and tests each feature as if it were a model's score: on splits A, B and
all, in both directions (feature f and -f), with the permutation test, the exact rank-sum test, the share beaten and
the detection score z. With this many tests only the Bonferroni-adjusted smallest p is informative.

The first line of this docstring is copied into blind_check.json as its "what" field.

Features of each candidate (8-bit RGB, 512x512; luminance Y = 0.299 R + 0.587 G + 0.114 B):
    mean_R, mean_G, mean_B   mean of each channel (0-255)
    luminance_std            standard deviation of Y
    saturation               mean HSV saturation (max - min) / max
    colorfulness             Hasler and Suesstrunk (2003): sqrt(sd_rg^2 + sd_yb^2) + 0.3 sqrt(mean_rg^2 + mean_yb^2)
    sharpness                variance of the Laplacian of Y
    high_freq_fraction       share of the spectral energy of Y (mean removed) above HF_RADIUS cycles per pixel
    png_bytes                size of the PNG file
    mad_to_source            mean absolute difference to the source photo (0-255)
    ssim_to_source           SSIM to the source (skimage, 7x7 windows, channel_axis over RGB)
    pixel_mse_to_others      pixel centrality: mean squared difference (0-255) to the other candidates, on
                             64x64 box-downsampled images (low = central)
    lpips_to_others          LPIPS centrality: mean LPIPS (AlexNet, v0.1, native 512x512, CPU) to the other
                             candidates (low = central)

Also reported: median LPIPS between the published image and its twins, between twins, and between the source and
the published image, over all recipes. Writes data/<dataset>/blind_check.json (CPU, a few minutes).

Text-to-image data has no source: the two source features are dropped, and one feature is added,
    clip_score               prompt alignment: cosine similarity of the CLIP ViT-L/14 image and prompt embeddings
                             (openai/clip-vit-large-patch14, CPU)
"""

from __future__ import annotations

import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from twintest import test
from twintest.data import Recipe
from twintest.paths import model_path

SEED = 2026  # relabelings of each test: test.relabeling_seed(SEED, "blind", feature, split, direction)
N_PERMUTATIONS = 20_000
HF_RADIUS = 0.25  # cycles per pixel: half the Nyquist frequency
CENTRALITY_SIZE = 64  # side of the box-downsampled images of the pixel centrality
SPLITS = ("A", "B", "all")
DIRECTIONS = {"published higher": 1.0, "published lower": -1.0}
FEATURES = {
    "mean_R": "mean red value (0-255)",
    "mean_G": "mean green value (0-255)",
    "mean_B": "mean blue value (0-255)",
    "luminance_std": "standard deviation of the luminance Y = 0.299 R + 0.587 G + 0.114 B",
    "saturation": "mean HSV saturation (max - min) / max",
    "colorfulness": "Hasler-Suesstrunk colorfulness",
    "sharpness": "variance of the Laplacian of the luminance",
    "high_freq_fraction": f"share of the luminance spectral energy above {HF_RADIUS} cycles per pixel",
    "png_bytes": "PNG file size in bytes",
    "mad_to_source": "mean absolute difference to the source photo (0-255)",
    "ssim_to_source": "SSIM to the source photo (skimage structural_similarity, channel_axis over RGB)",
    "pixel_mse_to_others": f"pixel centrality: mean squared difference to the other candidates on "
                           f"{CENTRALITY_SIZE}x{CENTRALITY_SIZE} box-downsampled images (low = central)",
    "lpips_to_others": "LPIPS centrality: mean LPIPS (AlexNet, v0.1, 512x512, CPU) to the other candidates "
                       "(low = central)",
}
PIXEL_FEATURES = tuple(FEATURES)[:-1]  # all but LPIPS, computed in a process pool
SOURCE_FEATURES = ("mad_to_source", "ssim_to_source")
CLIP_MODEL = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"  # the hub revision that is loaded
T2I_FEATURES = {**{k: v for k, v in FEATURES.items() if k not in SOURCE_FEATURES},
                "clip_score": "prompt alignment: cosine similarity of the CLIP ViT-L/14 image and prompt embeddings"}
T2I_PIXEL_FEATURES = tuple(f for f in PIXEL_FEATURES if f not in SOURCE_FEATURES)


def n_workers() -> int:
    return max(1, min(16, (os.cpu_count() or 2) - 2))


def luminance(x: np.ndarray) -> np.ndarray:
    """Rec. 601 luma of an (H, W, 3) array."""
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def image_features(rgb: np.ndarray, source: np.ndarray | None, png_bytes: int) -> list[float]:
    """Features of one candidate that depend only on itself and the source (uint8 arrays of shape H x W x 3); without
    a source (text-to-image) the two source features are left out."""
    from scipy.ndimage import laplace
    from skimage.metrics import structural_similarity

    x = rgb.astype(np.float64)
    y = luminance(x)
    top, bottom = x.max(2), x.min(2)
    saturation = np.divide(top - bottom, top, out=np.zeros_like(top), where=top > 0).mean()
    rg, yb = x[..., 0] - x[..., 1], 0.5 * (x[..., 0] + x[..., 1]) - x[..., 2]
    colorfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    energy = np.abs(np.fft.fft2(y - y.mean())) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(y.shape[0]), np.fft.fftfreq(y.shape[1]), indexing="ij")
    high_freq = energy[np.hypot(fy, fx) > HF_RADIUS].sum() / energy.sum()
    if source is None:
        return [float(v) for v in (*x.mean((0, 1)), y.std(), saturation, colorfulness, laplace(y).var(), high_freq,
                                   png_bytes)]
    return [float(v) for v in (*x.mean((0, 1)), y.std(), saturation, colorfulness, laplace(y).var(), high_freq,
                               png_bytes, np.abs(x - source).mean(),
                               structural_similarity(rgb, source, channel_axis=2, data_range=255))]


def pair_features(paths: tuple[Path | None, list[Path]]) -> np.ndarray:
    """(n_cand, n_features) pixel features of the candidates of one recipe; `paths` = (source, candidates)."""
    source_path, candidate_paths = paths
    source = None if source_path is None else np.asarray(Image.open(source_path).convert("RGB"))
    images = [Image.open(p).convert("RGB") for p in candidate_paths]
    small = np.stack([np.asarray(im.resize((CENTRALITY_SIZE,) * 2, Image.Resampling.BOX), dtype=np.float64)
                      for im in images])
    mse = ((small[:, None] - small[None]) ** 2).mean((2, 3, 4))  # (n_cand, n_cand) with a zero diagonal
    others = len(images) - 1
    return np.array([image_features(np.asarray(im), source, p.stat().st_size) + [mse[c].sum() / others]
                     for c, (im, p) in enumerate(zip(images, candidate_paths, strict=True))])


def lpips_matrices(recipes: list[Recipe], ks: list[int], log=print) -> np.ndarray:
    """(n_recipes, m, m) LPIPS between the candidates (indices 0..n_cand-1, as in Recipe.candidates) and, for edits,
    the source (index n_cand).

    Each image's AlexNet features are computed once at the native 512x512 and compared exactly as
    lpips.LPIPS.forward compares them (unit-normalized channels, learned channel weights, spatial mean, sum over the
    five layers), which avoids recomputing the features for every image pair.
    """
    import lpips
    import torch

    torch.set_num_threads(n_workers())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torchvision's deprecation warnings about `pretrained`, raised inside lpips
        net = lpips.LPIPS(net="alex", verbose=False).eval()
    with_source = recipes[0].source is not None
    n_images = len(ks) + 1 + int(with_source)
    a, b = np.triu_indices(n_images, 1)
    ta, tb = torch.from_numpy(a), torch.from_numpy(b)
    out = np.zeros((len(recipes), n_images, n_images))
    t0 = time.time()
    with torch.no_grad():
        for n, r in enumerate(recipes):
            paths = r.candidates(ks)
            if with_source:
                paths = paths + [r.source]
            images = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
            x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 127.5 - 1  # LPIPS input: [-1, 1]
            feats = [lpips.normalize_tensor(f) for f in net.net.forward(net.scaling_layer(x))]
            d = sum(net.lins[k]((f[ta] - f[tb]) ** 2).mean((1, 2, 3)) for k, f in enumerate(feats))
            out[n, a, b] = d.double().numpy()
            out[n, b, a] = d.double().numpy()
            if (n + 1) % 100 == 0:
                log(f"LPIPS: {n + 1}/{len(recipes)} recipes ({(time.time() - t0) / (n + 1):.2f} s/recipe)")
    return out


def clip_scores(recipes: list[Recipe], ks: list[int], log=print) -> np.ndarray:
    """(n_recipes, n_cand) cosine similarity between the CLIP image embedding of each candidate and its prompt (CPU,
    fp32). The model is read like every other one: from $TWINTEST_MODELS_DIR if it is there, else from the hub."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(n_workers())
    model = CLIPModel.from_pretrained(model_path(CLIP_MODEL), revision=CLIP_REVISION).eval()
    processor = CLIPProcessor.from_pretrained(model_path(CLIP_MODEL), revision=CLIP_REVISION)
    out = np.zeros((len(recipes), len(ks) + 1))
    t0 = time.time()
    with torch.no_grad():
        for n, r in enumerate(recipes):
            images = [Image.open(p).convert("RGB") for p in r.candidates(ks)]
            inputs = processor(text=[r.text], images=images, return_tensors="pt", padding=True, truncation=True)
            img = model.get_image_features(pixel_values=inputs["pixel_values"])
            txt = model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            # transformers >= 5 returns the projected embeddings as pooler_output of a model output
            if not torch.is_tensor(img):
                img = img.pooler_output
            if not torch.is_tensor(txt):
                txt = txt.pooler_output
            img = img / img.norm(dim=-1, keepdim=True)
            txt = txt / txt.norm(dim=-1, keepdim=True)
            out[n] = (img @ txt[0]).double().numpy()
            if (n + 1) % 100 == 0:
                log(f"CLIP: {n + 1}/{len(recipes)} recipes ({(time.time() - t0) / (n + 1):.2f} s/recipe)")
    return out


def blind_check(recipes: list[Recipe], ks: list[int], log=print) -> dict:
    """Compute every feature of the candidates [published, twin k for k in ks], test it on splits A, B and all in
    both directions, and return the summary."""
    t2i = recipes[0].source is None
    t0 = time.time()
    with Pool(n_workers()) as pool:  # before torch is imported: no fork of a multi-threaded process
        pixel = np.stack(pool.map(pair_features, [(r.source, r.candidates(ks)) for r in recipes], chunksize=4))
    log(f"pixel features of {len(recipes)} recipes: {time.time() - t0:.0f} s")
    n_cand = len(ks) + 1
    lp = lpips_matrices(recipes, ks, log)
    names = T2I_PIXEL_FEATURES if t2i else PIXEL_FEATURES
    features = {name: pixel[:, :, k] for k, name in enumerate(names)}
    features["lpips_to_others"] = lp[:, :n_cand, :n_cand].sum(2) / (n_cand - 1)
    if t2i:
        features["clip_score"] = clip_scores(recipes, ks, log)

    rows = []
    for name, f in features.items():
        for split in SPLITS:
            idx = [n for n, r in enumerate(recipes) if split in ("all", r.split)]
            for direction, sign in DIRECTIONS.items():
                x = sign * f[idx]
                rng = np.random.default_rng(test.relabeling_seed(SEED, "blind", name, split, direction))
                rows.append({"feature": name, "split": split, "direction": direction, "n_recipes": len(idx),
                             "share_beaten": test.share_beaten(x), "z": test.detection_score(x),
                             "p_permutation": test.permutation_p_value(x, N_PERMUTATIONS, rng),
                             "p_rank_sum": test.rank_sum_test(x)})
    tests = [(r[f"p_{kind}"], kind, r) for r in rows for kind in ("permutation", "rank_sum")]
    n_tests = len(tests)
    p_min, test_min, row_min = min(tests, key=lambda t: t[0])
    adjusted = min(1.0, p_min * n_tests)
    n_below = sum(p < 0.05 for p, _, _ in tests)
    survivors = [f"{r['feature']} ({r['split']}, {r['direction']}, {kind} test)" for p, kind, r in tests
                 if p * n_tests < 0.05]

    twin_pairs = np.triu_indices(n_cand - 1, 1)
    twins = lp[:, 1:n_cand, 1:n_cand][:, twin_pairs[0], twin_pairs[1]]
    lpips_medians = {"resolution": "512x512 (native)", "net": "AlexNet, LPIPS v0.1", "n_recipes": len(recipes),
                     "published_vs_twin": float(np.median(lp[:, 0, 1:n_cand])),
                     "twin_vs_twin": float(np.median(twins))}
    if not t2i:
        lpips_medians["source_vs_published"] = float(np.median(lp[:, n_cand, 0]))
    medians = (f"Median LPIPS: published vs twin {lpips_medians['published_vs_twin']:.3f}, twin vs twin "
               f"{lpips_medians['twin_vs_twin']:.3f}.")
    if survivors:
        conclusion = (f"{len(survivors)} of {n_tests} tests survive Bonferroni correction at 0.05: "
                      f"{'; '.join(survivors)}. {medians}")
    else:
        conclusion = (f"No model-free feature tells the published images from their twins. The smallest of {n_tests} "
                      f"p-values is {p_min:.2g} ({row_min['feature']}, split {row_min['split']}, "
                      f"{row_min['direction']}, {test_min} test), {adjusted:.2g} after Bonferroni correction; "
                      f"{n_below} of {n_tests} p-values are below 0.05 ({0.05 * n_tests:.1f} expected by chance). "
                      f"{medians}")
    return {"what": __doc__.strip().splitlines()[0],
            "settings": {"n_recipes": len(recipes), "candidates": ["published"] + [f"twin_{k}" for k in ks],
                         "splits": list(SPLITS), "directions": list(DIRECTIONS), "n_permutations": N_PERMUTATIONS,
                         "seed": SEED, "high_freq_radius_cycles_per_pixel": HF_RADIUS,
                         "centrality_size": CENTRALITY_SIZE, "clip_model": CLIP_MODEL if t2i else None,
                         "clip_revision": CLIP_REVISION if t2i else None},
            "features": T2I_FEATURES if t2i else FEATURES,
            "n_tests": n_tests,
            "smallest_p": {"p": p_min, "test": test_min, "feature": row_min["feature"], "split": row_min["split"],
                           "direction": row_min["direction"]},
            "bonferroni_smallest_p": adjusted,
            "n_bonferroni_significant": len(survivors),
            "n_p_below_0.05": n_below,
            "expected_p_below_0.05": 0.05 * n_tests,
            "lpips_medians": lpips_medians,
            "conclusion": conclusion,
            "tests": rows}
