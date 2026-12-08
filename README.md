# TwinTest

**An exact test of whether a model was fine-tuned on published generated data.**

This repository holds the code of the paper

> Onur Can Üner and Ramazan Gokberk Cinbis, "TwinTest: An Exact Test of Fine-Tuning on Published Generated Data,"
> submitted to IEEE Signal Processing Letters, 2026.

![The published sample and its twins, the test, and the rank of the published sample among its twins](docs/overview.png)

A provider runs a generative model and publishes some of its outputs: images from a text-to-image or editing
model, or responses from a language model. Later a model appears that may have been fine-tuned on those outputs.
TwinTest tests whether it was. A model that trained on the published outputs is flagged; a model that did not is
flagged with a probability that is bounded exactly. The test needs no watermark or any other change to the
published outputs. It needs the suspect's losses (from its weights or, for language models, token log-probabilities)
and the base model the suspect was fine-tuned from.

## How it works

Every published output came from a generator, a prompt and a random seed. Running the same generator on the same
prompt with other seeds gives **twins**: outputs that could equally well have been published, but that the owner
keeps secret. For each prompt, the published sample and five twins are the six **candidates** of the test.

1. **Score** ([`twintest/score.py`](twintest/score.py)). The suspect's loss is computed on every candidate. Some
   outputs are easier than others for every model, and a model fine-tuned on any outputs of the generator adapts
   to the generator's general style. Both effects hide the extra drop in loss on the samples a model was trained
   on. Each loss is therefore calibrated with **reference models**: fine-tunes of the suspect's base model that
   the owner trains on one more twin of every prompt (twin 7) and that never see a candidate. The score of a
   candidate is the mean loss of the reference models minus the loss of the suspect, normalized over the six
   candidates of its prompt.
2. **Test** ([`twintest/test.py`](twintest/test.py)). A model that did not train on the published samples has no
   information about which candidate of a prompt was published, so for such a model the published sample is a
   uniformly random one of the six. The test adds up the scores of the published samples over all prompts and
   compares the sum with the sums obtained when a random candidate of every prompt is relabeled as the published
   one. The resulting p-value is exact: a model that did not train on the published samples is flagged at level
   α with probability at most α. The randomness behind this bound comes from how the data were published, so
   nothing is assumed about the suspect or its losses.
3. **Keyed publication** ([`twintest/keys.py`](twintest/keys.py)). The owner can let a secret key choose which
   stored output of each prompt is published. Every candidate is then published with probability exactly 1/6, and
   a time-stamped hash of the key shows that it was fixed before the release. The same module derives all seeds of
   a dataset from a key (keyed seeds), so twins need no storage.
4. **Planning** ([`twintest/planning.py`](twintest/planning.py)). The number of prompts is fixed in advance from
   pilot models, and a dress rehearsal confirms it: models trained on twin 6 are tested with twin 6 in the place of
   the published sample.

## Terms

| Term | Meaning |
|---|---|
| published sample, twin k | the output of a prompt that is released, and the output of the same generator call with another seed (k = 1 to 7) |
| candidates | the published sample and twins 1-5 of a prompt: what the test compares |
| published / unpublished prompts | prompts whose published sample is released (split `A`), and control prompts of which nothing is released (split `B`) |
| suspect | the model that is tested |
| guilty model | a model of our experiments that was fine-tuned on the published samples |
| innocent model | a model trained like a guilty one with twin 6 in place of every published sample; in the dress rehearsal the same models serve as **check models** |
| reference model | a fine-tune of the suspect's base model on twin 7; it calibrates the losses and is never tested |
| control test | a test that must not flag: an innocent model, or any model on the unpublished prompts |
| recipe | the code's word for one prompt with everything the generator receives: a caption, a source photo with an edit instruction, or a chat or math prompt |
| z | the detection score: the sum of the published samples' normalized scores divided by √n, for n prompts; for a model that did not train on them it has mean 0 and variance at most 1 |
| mu | the average per-prompt signal, z / √n |
| p | the Monte Carlo p-value of 20,000 random relabelings; a model is flagged when p ≤ 0.001 |
| 5.968 | the detection score the planning aims at: Φ⁻¹(0.999) + Φ⁻¹(0.998), for a test at level 0.001 that flags a guilty model with probability 0.998 |

## Repository layout

```
twintest/           the method and the pipeline around it
  score.py            calibrated scores from loss tables
  test.py             the exact permutation test, the multi-view test, a bound on the exact p-value
  planning.py         the number of prompts and the dress-rehearsal check
  keys.py             keyed publication and keyed seeds
  analysis.py         the check and test stages: loss tables in, results out
  data.py, formats.py, blindcheck.py, config.py
                      datasets and seed rules, preprocessing views, a model-free check of the samples, configs
  generators/         the generators of published samples and twins (FLUX.2 [klein], Qwen-Image, Krea 2)
  suspects/           LoRA fine-tuning and loss computation for image models
  text/               the same pipeline for language models
run.py              the pipeline, one stage at a time
configs/            the fourteen settings of the paper: datasets and experiments
scripts/            builds the prompt sources and the public training data from their original sources
examples/           loss tables of two settings and a quick start that runs on a CPU
preregistration/    hashes and time-stamp proofs of the registered studies; the keys of the keyed experiments
docs/               the extended results of the paper, the overview figure
tests/              unit tests (CPU)
```

## Installation

Python 3.12 or later.

```bash
git clone https://github.com/OnurUner/twintest.git && cd twintest
python -m venv .venv && source .venv/bin/activate
pip install -e .                        # the test itself: scores, permutation test, planning, keys
pip install -e ".[pipeline,checks]"     # adds data generation, fine-tuning, loss computation and the blind check
pip install -e ".[data]"                # adds what scripts/ needs to build the prompt sources and the public data
```

The base installation needs only NumPy, PyYAML and Pillow. The `pipeline` extra pins the versions of PyTorch,
diffusers, transformers and PEFT with which the paper's results were produced. Model weights are read from the
Hugging Face hub at the revisions the configs name, or from `$TWINTEST_MODELS_DIR/<repository id>` when that folder
exists; a token for gated models can be given as `HF_TOKEN` in a `.env` file at the repository root.

## Quick start

`examples/` holds the loss tables of two settings of the paper, so the test can be run in a few seconds without a
GPU:

```bash
python examples/quickstart.py
```

```
FLUX.2 [klein] -> FLUX.2 [klein], text-to-image (Table I, first row)
model        prompts         n       z      mu         p  flagged
guilty_1     published     216   10.53   0.716     5e-05  yes   (exact p-value below 1e-24)
guilty_1     unpublished   300    0.56   0.033      0.28  no
...
innocent_1   published     216   -0.48  -0.033      0.69  no
innocent_1   unpublished   300    0.50   0.029      0.31  no
...
dress-rehearsal check (twin 6 as the published sample): z = 11.36, 12.41, 12.58; required 5.968: passed
```

The guilty models are flagged on the published prompts, and no control test is flagged. With 20,000 relabelings
the smallest possible p-value is 1/20,001; the note after a flagged test bounds the exact p-value over all
relabelings.

The same test on your own numbers needs only an array of losses per model:

```python
from twintest.score import calibrated_scores
from twintest.test import twin_test

# losses[i, k, e]: prompt i, candidate k (0 is the published sample, 1-5 are its twins), evaluation e
scores = calibrated_scores(suspect_losses, [reference_1_losses, reference_2_losses, reference_3_losses])
result = twin_test(scores, n_relabelings=20000, seed=0, alpha=1e-3)
print(result["z"], result["p"], result["flagged"])
```

`python -m twintest.analysis --suspect suspect.npz --references ref_1.npz ref_2.npz ref_3.npz` does the same for
loss tables in the format of [`twintest/score.py`](twintest/score.py), and
[`examples/README.md`](examples/README.md) shows how to run the last stages of the pipeline on the example tables.

## The pipeline

`run.py` runs one stage at a time and skips what already exists. A dataset config (`configs/data/`) describes the
generator, the prompts and the seeds; an experiment config (`configs/`) describes the models that are trained on a
dataset and how they are scored and tested. [`configs/README.md`](configs/README.md) explains the fields.

| Stage | Reads | Writes | Runs on |
|---|---|---|---|
| `recipes` | the prompt source | the prompts of `data/<dataset>/` (images: `manifest.jsonl` with seeds and roles; text: `prompts.jsonl`) | CPU |
| `generate` | the prompts | the published sample and seven twins of every prompt (text: `manifest.jsonl` with the kept responses) | GPU |
| `blindcheck` | the samples | `blind_check.json`: no model-free property may tell published samples from twins | CPU |
| `train` | the dataset, other public data | `outputs/<experiment>/models/<model>/`: the fine-tuned weights and a training record | GPU |
| `score` | the models, the candidates | `outputs/<experiment>/losses/<model>.npz` | GPU |
| `check` | the losses | `check.json`: the dress-rehearsal check | CPU |
| `test` | the losses | `tests.json` and a `README.md` with every test | CPU |

The first image setting of the paper, from the prompts to the test:

```bash
# Prompts, and the public data that are mixed into the training sets (scripts/README.md)
python scripts/prepare_coco_prompts.py --coco /path/to/coco2017 --fetch
python scripts/prepare_other_data.py --source sharegpt4o
python scripts/prepare_other_data.py --source diffusiondb

# The first seed's output and seven twins of every prompt
python run.py configs/data/t2i_klein.yaml

# Keyed publication: a secret key assigns the roles of the stored outputs
python -m twintest.keys new keys/t2i_klein.key        # prints the commitment to time-stamp, never the key
python -m twintest.keys assign --source data/t2i_klein --out data/t2i_klein_keyed --key-file keys/t2i_klein.key
python run.py configs/data/t2i_klein_keyed.yaml --stage blindcheck
python -m twintest.keys export --dataset data/t2i_klein_keyed --out release/t2i_klein   # what is released

# Reference models (twin 7), innocent models (twin 6) and guilty models (published samples), then their losses
python run.py configs/t2i_klein_references.yaml
python run.py configs/t2i_klein.yaml --stage train
python run.py configs/t2i_klein.yaml --stage score

# The dress-rehearsal check and the test
python run.py configs/t2i_klein.yaml --stage check
python run.py configs/t2i_klein.yaml --stage test     # outputs/t2i_klein/tests.json and README.md
```

After `assign`, the published sample of a prompt is the stored output that the key chose, which is usually not the
first seed's output. `export` writes exactly what the owner releases: the published sample of every published
prompt, and no twin, seed or unpublished prompt. The commitment that `new` prints is the SHA-256 of the key; to
show later that the key predates the release, time-stamp it before releasing anything, for example by saving it
to a file and stamping that file with [OpenTimestamps](https://opentimestamps.org) (`ots stamp <file>`).

A text setting runs the same way. The paper fixes its number of prompts at 300, so the `check` stage is not needed:

```bash
python run.py configs/data/chat_qwen.yaml             # after scripts/prepare_text_prompts.py and prepare_other_data.py
python -m twintest.keys new keys/chat_qwen.key
python -m twintest.keys assign --source data/chat_qwen --out data/chat_qwen_keyed --key-file keys/chat_qwen.key
python run.py configs/data/chat_qwen_keyed.yaml --stage blindcheck
python -m twintest.keys export --dataset data/chat_qwen_keyed --out release/chat_qwen
python run.py configs/chat_qwen_references.yaml
python run.py configs/chat_qwen.yaml
```

Every GPU stage runs on one GPU. `--models guilty_1` trains or scores one model at a time, which spreads the stages
over the jobs of a cluster. With `TWINTEST_CKPT_EVERY=<steps>` in the environment, the training of an image model
writes resumable checkpoints, so a job that hits its time limit is continued by running the same command again.
The paper's runs used NVIDIA H100 and H200 GPUs; testing the smallest image setting took 8.5 GPU-hours (Table E15
of the extended results).

### Twins without a key, and twins made later

Keyed publication needs the twins before the release. Data that were already released can still be tested: the
owner generates the twins afterwards, once, from new secret seeds. For an image dataset,
`seeds: {published: <base>, key_file: <key>}` in the dataset config keeps the seeds of the released samples and
derives the seeds of the twins from a key. Files that already exist are never generated again, so the released
images can be put in place (`data/<dataset>/items/<id>/published.png`) before the `generate` stage makes the twins.
With `seeds: {key_file: <key>}` every seed of a new dataset comes from the key
([`twintest/data.py`](twintest/data.py)). Without a key that assigns the roles, the test is exact if the outputs
of a prompt are independent and identically distributed across seeds.

### How many prompts

The number of published prompts is chosen before any suspect is tested
([`twintest/planning.py`](twintest/planning.py)):

1. **Pilot.** Train guilty models with this pipeline on a separate set of prompts and take the smallest `mu` of
   their tests (`outputs/<experiment>/tests.json`).
2. **Count.** Two safety margins and a rounding give the number of prompts; set it as `published:` in the dataset
   config.
3. **Check.** Train the innocent models and run the `check` stage. They were trained on twin 6, so they are guilty
   models for twin 6: tested with twin 6 as the published sample, each must reach z ≥ 5.968.
4. **Enlarge.** If the check fails, `check.json` gives the number of prompts to use instead; the check is repeated
   once at that number.

```python
from twintest import planning

planning.planned_prompts(mu_pilot=0.5)                     # {'n_0': 223, 'n_plan': 349}
planning.prompt_count(349, available=1500)                 # 360
planning.enlarged_count(708, z_star=5.20, available=1500)  # 1464: one enlargement after a failed check
```

No step looks at which candidate was published, so the planning leaves the false-alarm bound intact.

### Testing a suspect of your own

A suspect that was not trained by this pipeline enters an experiment config as
`my_suspect: {lora: path/to/folder, score_on: [A]}`; the `score` and `test` stages then treat it like any other
model. The reference models must be fine-tunes of the suspect's base model (`suspect:` in the config).

- **Image models.** The folder holds `pytorch_lora_weights.safetensors` in the layout diffusers writes
  (`transformer.<module>.lora_A.weight`, `...lora_B.weight`) and a `lora_config.json` with `r`, `lora_alpha` and
  `target_modules`, which must name exactly the adapted modules.
- **Language models.** The folder is a PEFT adapter (`adapter_config.json`) or a fully fine-tuned model
  (`config.json`).
- **Anything else.** Compute the losses of the suspect and of the reference models on every candidate, with the same
  noise for all candidates of a prompt, and pass them to `twin_test` as shown in the quick start.

### Preprocessed copies

A suspect may have trained on resized, cropped or recompressed copies of the published images. A **view** scores
every candidate after a fixed transform, with reference models that were trained on copies preprocessed in the same
way. In the configs of a view, the reference models have `pipeline: format_jpeg` (or `format_resize`,
`format_crop`, `format_combined`) and the `score` section has `view: jpeg75` (or `resize640`)
([`twintest/formats.py`](twintest/formats.py)). One experiment per view gives one loss table per model and view;
`multi_view_test` combines them in one exact test:

```python
from twintest.analysis import score_matrix
from twintest.score import load_losses
from twintest.test import multi_view_test

views = {}
for view in ("original", "jpeg"):       # one experiment per view: outputs/my_setting_<view>/
    folder = f"outputs/my_setting_{view}/losses"
    references = [load_losses(f"{folder}/reference_{i}.npz") for i in (1, 2, 3)]
    views[view] = score_matrix(load_losses(f"{folder}/my_suspect.npz"), references, split="A")
print(multi_view_test(views, n_relabelings=200000, seed=0))
```

## The paper's experiments

`configs/` holds the fourteen settings of Table I: eight image settings (FLUX.2 [klein], Qwen-Image and Krea 2 as
generators; text-to-image and editing) and six text settings (Qwen3-8B and Olmo-3-7B as generators; chat and math).
Each setting has three guilty, three innocent and three reference models. Running the pipeline with these configs
repeats the experiment of Table I: it generates the datasets, trains the models and tests them.

[`docs/extended_results.pdf`](docs/extended_results.pdf) reports the comparisons with other tests, the ablations
and the guilty models trained under other conditions; [`configs/README.md`](configs/README.md) lists the config
fields of those conditions. That document calls a test an audit and a dataset without a key a fixed-seed run.

[`preregistration/`](preregistration/) holds the hashes and time-stamp proofs of the registered studies and the
keys of the keyed experiments, with a script that checks them.

## Tests

```bash
python -m unittest discover -s tests
```

The tests run on a CPU in about a minute. `test_core_*` cover the statistics, the keys, the configs, the example
tables and the registration record; `test_scripts` covers the data-preparation rules; `test_pipeline_*` cover the
pipeline end to end with small stand-in models. A test module whose extra (`pipeline` or `checks`) is not installed
is skipped with a note.

## Citation

```bibtex
@unpublished{uner2026twintest,
  title  = {{TwinTest}: An Exact Test of Fine-Tuning on Published Generated Data},
  author = {{\"U}ner, Onur Can and Cinbis, Ramazan Gokberk},
  note   = {Submitted to IEEE Signal Processing Letters},
  year   = {2026}
}
```

## License

All code, including `preregistration/verify.py`, is released under the [MIT License](LICENSE). The extended results
(`docs/extended_results.pdf`), the example loss tables (`examples/`) and the registration record (`preregistration/`:
the JSON file, the proofs and the keys) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure `docs/overview.png` is from the paper, and
all rights to it are reserved. The prompt sources and public datasets that `scripts/` downloads keep their own
licenses, which each script names.
