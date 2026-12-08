# Data preparation

The pipeline reads two kinds of input from `data/`: **prompt sources** (the prompts that the generator answers) and
**other data** (public data that are mixed into the training sets and are never tested). These scripts build both
from the original public sources, at pinned revisions and with fixed seeds. Each script's opening comment states its
rule step by step. They need the `data` extra: `pip install -e ".[data]"`.

| Script | Writes | From |
|---|---|---|
| `prepare_coco_prompts.py` | `data/prompts_coco`: 1,500 published and 300 unpublished prompts, each a photo with a caption (text-to-image) and an edit instruction (editing) | COCO 2017 |
| `prepare_text_prompts.py` | `data/prompts_oasst1`, `data/prompts_gsm8k`: 1,200 chat prompts and 1,200 math questions | OpenAssistant OASST1, GSM8K |
| `prepare_other_data.py` | `data/other_*`: the public data of the training sets | see below |

## Images

```bash
python scripts/prepare_coco_prompts.py --coco /path/to/coco2017 --fetch
python scripts/prepare_other_data.py --source sharegpt4o      # guilty and innocent models, text-to-image
python scripts/prepare_other_data.py --source gptimage_edit   # guilty and innocent models, editing
python scripts/prepare_other_data.py --source diffusiondb     # reference models, text-to-image
python scripts/prepare_other_data.py --source magicbrush      # reference models, editing
```

`--coco` needs the COCO 2017 annotation files; `--fetch` downloads the selected photos one by one.

## Text

Two exclusions keep the prompts and the public training data apart: the paper's prompts leave out every prompt
that occurs in the public data, and the public data leave out every prompt of the separate prompt sets that precede
the paper's prompts in the seeded order. The sets are therefore built in this order:

```bash
python scripts/prepare_text_prompts.py --source oasst1 --out data/aside_oasst1
python scripts/prepare_text_prompts.py --source gsm8k --out data/aside_gsm8k
python scripts/prepare_other_data.py --source tulu3 --exclude data/aside_oasst1 --exclude data/aside_gsm8k
python scripts/prepare_text_prompts.py --source gsm8k --start-after data/aside_gsm8k --n 4000 --match equal \
    --exclude data/other_text_tulu3 --out data/aside_gsm8k_more
python scripts/prepare_other_data.py --source smoltalk \
    --exclude data/aside_oasst1 --exclude data/aside_gsm8k --exclude data/aside_gsm8k_more
python scripts/prepare_other_data.py --source ultrafeedback \
    --exclude data/aside_oasst1 --exclude data/aside_gsm8k --exclude data/aside_gsm8k_more
python scripts/prepare_text_prompts.py --source oasst1 --start-after data/aside_oasst1 --id-prefix oa14_ \
    --exclude data/other_text_tulu3 --exclude data/other_text_smoltalk --exclude data/other_text_ultrafeedback
python scripts/prepare_text_prompts.py --source gsm8k --start-after data/aside_gsm8k_more --id-prefix gs7_ \
    --exclude data/other_text_tulu3 --exclude data/other_text_smoltalk --exclude data/other_text_ultrafeedback
```

The last two commands write `data/prompts_oasst1` and `data/prompts_gsm8k`, the prompt sources of the text
datasets, with the prompt ids of the paper's data (`oa14_0000`, `gs7_0000`, ...). The `aside_*` folders hold the
separate prompt sets that come first in the seeded order; they are rebuilt so that the paper's prompts start at
the same position. Guilty and innocent models train on Tulu 3, reference models on SmolTalk; UltraFeedback
screens the chat prompts.

## Sources and licenses

| Data | Source | License |
|---|---|---|
| Photos, captions, objects | COCO 2017 | images: the Flickr licenses named in the annotations; annotations: CC BY 4.0 |
| Chat prompts | `OpenAssistant/oasst1` | Apache-2.0 |
| Math questions | `openai/gsm8k` | MIT |
| Text-to-image rows | `FreedomIntelligence/ShareGPT-4o-Image` | Apache-2.0 |
| Editing rows | `UCSC-VLAA/GPT-Image-Edit-1.5M` | CC BY 4.0 |
| Text-to-image rows of the reference models | `poloclub/diffusiondb` | CC0 1.0 |
| Editing rows of the reference models | `osunlp/MagicBrush` | CC BY 4.0 |
| Text rows | `allenai/tulu-3-sft-mixture` | ODC-BY |
| Text rows of the reference models | `HuggingFaceTB/smoltalk` (smol-magpie-ultra) | Apache-2.0 |
| Screening of the chat prompts | `HuggingFaceH4/ultrafeedback_binarized` | MIT |

Every output folder gets a `README.md` with its source, revision, license, rule and counts. An existing output
folder is never overwritten.
