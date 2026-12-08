# Configs

Two kinds of YAML file drive `run.py`. A **dataset config** (`configs/data/`) says how the published samples and
their twins are made. An **experiment config** (`configs/`) names a dataset and says which models are trained on
it, how they are scored and how they are tested. Relative paths are taken from the repository root.

## The fourteen settings of the paper

A setting is a generator and the base model that suspects fine-tune. `<setting>.yaml` holds the guilty and innocent
models and the test; `<setting>_references.yaml` holds the reference models, which are trained with other settings
and on other public data.

| Setting | Generator → base model | Task | Dataset | Published prompts |
|---|---|---|---|---|
| `t2i_klein` | FLUX.2 [klein] 9B → FLUX.2 [klein] base 9B | text-to-image | `t2i_klein` | 216 |
| `t2i_qwen` | Qwen-Image-2.1-Turbo → Qwen-Image-2.1 | text-to-image | `t2i_qwen` | 1,500 |
| `t2i_krea` | Krea-2-Turbo → Krea-2-Raw | text-to-image | `t2i_krea` | 1,464 |
| `t2i_krea_to_klein` | Krea-2-Turbo → FLUX.2 [klein] base 9B | text-to-image | `t2i_krea` | 1,464 |
| `edit_klein` | FLUX.2 [klein] 9B → FLUX.2 [klein] base 9B | image editing | `edit_klein` | 1,068 |
| `edit_klein_to_qwen` | FLUX.2 [klein] 9B → Qwen-Image-2.1 | image editing | `edit_klein` | 1,068 |
| `edit_qwen` | Qwen-Image-2.1-Turbo → Qwen-Image-2.1 | image editing | `edit_qwen` | 1,500 |
| `edit_qwen_to_klein` | Qwen-Image-2.1-Turbo → FLUX.2 [klein] base 9B | image editing | `edit_qwen` | 1,500 |
| `chat_qwen` | Qwen3-8B → Qwen3-1.7B | chat | `chat_qwen` | 300 |
| `chat_qwen_to_olmo` | Qwen3-8B → OLMo-2-1B | chat | `chat_qwen` | 300 |
| `chat_olmo` | Olmo-3-7B-Instruct → OLMo-2-1B | chat | `chat_olmo` | 300 |
| `chat_olmo_to_qwen` | Olmo-3-7B-Instruct → Qwen3-1.7B | chat | `chat_olmo` | 300 |
| `math_qwen` | Qwen3-8B → Qwen3-1.7B | math | `math_qwen` | 300 |
| `math_qwen_to_olmo` | Qwen3-8B → OLMo-2-1B | math | `math_qwen` | 300 |

Every dataset also has 300 unpublished prompts, on which every test is a control test. In every setting a guilty
model fine-tunes the base model for one LoRA epoch on the published samples and on public data, with a 15% share of
published samples. An innocent model is trained the same way with twin 6 in place of every published sample. A
reference model is trained on twin 7 and 1,700 rows of other public data, for two epochs at half the LoRA rank.

Each dataset has two configs. `<dataset>.yaml` generates eight outputs per prompt. `<dataset>_keyed.yaml` describes
the keyed dataset that `python -m twintest.keys assign` derives from it; the experiments use the keyed dataset.

**Data without a key.** In `<dataset>.yaml` itself the first seed's output is the published sample. To test such a
dataset, copy `<setting>.yaml` and `<setting>_references.yaml`, give both copies a new `name:` and the line
`data: configs/data/<dataset>.yaml`, point the `same_as:` entries at the new references experiment, and train
every model again. Models trained on a keyed dataset cannot be reused: its published samples are other outputs,
and a key that assigns all eight roles also changes twins 6 and 7.

## Dataset config

```yaml
name: t2i_klein                # the dataset lives in data/t2i_klein/
task: t2i                      # t2i or edit (images), chat or math (text)
recipes: data/prompts_coco     # the prompt source (scripts/)
published: 216                 # images: use the first 216 published prompts of the source, and all unpublished ones

generator:                     # the model that makes the published samples and the twins, and its sampling settings
  name: klein                  # klein, qwen or krea (twintest/generators/); llm for text (twintest/text/llm.py)
  model: black-forest-labs/FLUX.2-klein-9B
  revision: 92196c8e11f7b6cf2b7493e037d8c5345c559216   # the hub revision that is loaded
  steps: 4
  ...

seeds:                         # the seed of every output (twintest/data.py)
  published: 6000000           # first sample of prompt j: 6000000 + j
  twin: 7000000                # twin k of prompt j: 7000000 + 100 j + k

twins:                         # the role of every twin number
  test: [1, 2, 3, 4, 5]        # with the published sample: the six candidates of the test
  innocent: [6]                # trains innocent and check models
  reference: [7]               # trains reference models
```

The other entries of `generator` are its sampling settings: `steps`, `guidance`, `resolution` and, for generators
that render larger images and scale them down, `generate_resolution`; the Qwen generator reads its text encoder and
VAE from a second repository (`text_and_vae_model`, `text_and_vae_revision`). The classes in `twintest/generators/`
describe them. A text generator has `temperature`, `top_p`, `top_k`, `min_p`, `max_new_tokens`, `batch_prompts`
(prompts per generation call) and the chat-template options `template` and `system` (`twintest/text/llm.py`).

Other seed rules: `seeds: {key_file: keys/<name>.key}` derives every seed from a secret key (keyed seeds), and
`seeds: {published: <base>, key_file: keys/<name>.key}` keeps the seeds of samples that were already released and
derives only the twins' seeds from the key. Two optional fields: `data_dir` (another folder than `data/<name>`) and
`limit` (only the first prompts, for a quick trial).

A text dataset has, instead of `published`, a `text` section and two seeds:

```yaml
seeds: {sample: 14100000, split: 14190}   # the sampling seeds and the random split
text:
  n_prompts: 1200              # prompts read from the source
  n_recipes: 600               # prompts kept: 300 published and 300 unpublished, split at random
  draws: 12                    # responses sampled per prompt
  samples: 8                   # responses kept per prompt: the first 8 that are complete (math: and correct)
  chunk_prompts: 160           # prompts sampled per chunk
```

A prompt with fewer than eight passing responses is dropped. The same rule selects the published response and its
twins, so they stay exchangeable. `n_split_a` sets another number of published prompts than half of `n_recipes`.

## Experiment config

```yaml
name: t2i_klein                          # results go to outputs/t2i_klein/
description: ...
data: configs/data/t2i_klein_keyed.yaml  # the dataset
other_data: data/other_t2i_sharegpt4o    # public data mixed into every training set of this experiment
suspect:                                 # the base model that is fine-tuned
  {family: klein, model: black-forest-labs/FLUX.2-klein-base-9B, revision: 32773329fbe7e81a90ef971740e8ba4b0364ecf3}
train: {lora_rank: 32, lora_alpha: 32, lr: 0.0001, batch_size: 4, ...}    # the fine-tuning settings

models:
  innocent_1: {images: innocent, other_rows: 1224, order_seed: 16721, noise_seed: 174000000, lora_seed: 16731, score_on: [A, B]}
  guilty_1: {images: published, other_rows: 1224, order_seed: 16721, noise_seed: 174000000, lora_seed: 16731, score_on: [A, B]}
  reference_1: {same_as: t2i_klein_references/reference_1, images: reference, score_on: [A, B]}

score:
  sigmas: [0.5, 0.75]                    # the noise levels at which the loss is computed
  sigma_grid: [0.25, 0.5, 0.75, 0.9]     # fixes the number each noise level has in the noise seeds
  noise_seed: 46000000                   # noise draw d uses the seed noise_seed + 100000 d
  noise_draws: 8                         # noise draws per level; the same noise for every candidate and every model
  order_seed: 4242                       # the order in which the candidates of a prompt are scored
  candidates: [1, 2, 3, 4, 5, 6]         # twins scored beside the published sample (twin 6 for the check)

test:
  references: [reference_1, reference_2, reference_3]
  candidates: [1, 2, 3, 4, 5]            # twins compared with the published sample
  n_relabelings: 20000
  seed: 2026
  alpha: 0.001
```

A config without a `test` section, such as `<setting>_references.yaml`, only trains and scores its models.

### The fields of a model

| Field | Meaning |
|---|---|
| `images` | what the model trains on: `published` (a guilty model), `innocent` (twin 6), `reference` (twin 7); for text the same words name the responses. Without it the model is the base model as it is |
| `other_rows`, `other_skip` | rows of `other_data` added to the training set, and how many of its first rows to skip |
| `schedule`, `epochs` | `single_pass` (one epoch, the default) or `per_epoch` with a number of epochs |
| `order_seed`, `noise_seed`, `lora_seed` | the order of the training samples, the training noise (images), the LoRA initialization |
| `score_on` | the prompts whose candidates are scored: `A` (published prompts), `B` (unpublished prompts) |
| `same_as` | `<experiment>/<model>`: use that trained model and its losses |
| `lora` | a suspect trained elsewhere: the folder of its weights; it is scored and tested, not trained |

Fields for guilty models trained under other conditions (Section III-D of the paper and the extended results):

| Field | For | Meaning |
|---|---|---|
| `recipe_rows`, `recipe_seed` | both | train on only `recipe_rows` of the published prompts, a seeded random subset |
| `recipe_first` | images | take the first `recipe_rows` published prompts instead of a random subset |
| `score_trained_only` | images | score the published prompts only where the model trained on them |
| `init_from` | both | continue the training of another model: for images `<experiment>/<model>`, for text the name of a model of the same experiment |
| `full_ft` | text | full fine-tuning instead of LoRA (learning rate `train.full_ft_lr`) |
| `flip` | images | mirror each training image with probability 1/2 |
| `captions` | images | a file of other captions for the training samples |
| `pipeline` | images | preprocess every training sample (`format_jpeg`, `format_crop`, `format_resize`, `format_combined`; `twintest/formats.py`) |
| `transform`, `copies_from`, `copies_per_recipe` | text | a changed training set, for example paraphrased responses or further responses of the generator (`twintest/text/data.py`) |

A field that does not apply to a model's kind is ignored.

### Other fields

| Field | Meaning |
|---|---|
| `suspect.family` | `klein`, `qwen` or `krea` for image models; for language models a name that is only recorded |
| `suspect.revision` | the hub revision of the base model |
| `suspect.resolution` | images: the training and scoring resolution (default 512) |
| `suspect.template`, `system`, `end_of_turn`, `max_length` | text: options of the chat template, a system prompt, the end-of-turn token and the longest sequence in tokens |
| `train.micro_batch` | text: the batch of one forward pass; gradients are accumulated to `batch_size` |
| `train.max_steps` | stop after this many optimizer steps (quick trials) |
| `score.view` | images: score every candidate in a preprocessing view (`jpeg75` or `resize640`) |
| `score.noise_seed_step` | the seed step between noise draws (default 100000) |
| `score.max_tokens`, `max_logits` | text: the token budget of a scoring batch |
| `test.available_prompts` | the largest number of published prompts the prompt source offers; caps the enlargement the `check` stage proposes |
| `prompt_window` | images: how many prompts are embedded at a time (default 512) |

A text experiment has no noise: its `score` section names the twins to score and the token budget of a batch.
