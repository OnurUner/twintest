# Registered studies, time-stamp proofs and keys

The design, the score and the decision rules of each study of the paper were written into a text before the study's
models were trained or its scores computed. The SHA-256 hash of that text was written into a dated list of file
hashes, and the list was time-stamped with [OpenTimestamps](https://opentimestamps.org), which anchors the list's
SHA-256 digest in a Bitcoin block. This folder holds the hashes, the proofs and the secret keys of the keyed
experiments, with a script that checks them:

```bash
python preregistration/verify.py             # keys against their commitments, proofs against the registered digests
python preregistration/verify.py --online    # also compares every proof with its Bitcoin block header
```

## Registered studies

The rows follow the table "Registered studies" of the [extended results](../docs/extended_results.pdf) (Table E14),
which calls a test an audit and a dataset without a key a fixed-seed run.

| # | Study | What its text fixes | Text frozen | SHA-256 of the text | Bitcoin block (its time) |
|---|---|---|---|---|---|
| 1 | Pilot models of the image settings | per-prompt signals of the pilot models; first step of the prompt-count planning | 2026-11-11 17:48 | `9e196d94023c69e1…` | 975458 (2026-11-11 20:41) |
| 2 | Table I, images, datasets without a key | data, models, prompt-count planning, dress-rehearsal check and decision rules | 2026-11-12 07:19 | `bf0a06884efd33da…` | 975522 (2026-11-12 07:28) |
| 3 | Table I, text (math), dataset without a key | new math prompts and their models | 2026-11-12 18:26 | `9659b33da434705a…` | 975570 (2026-11-12 18:43) |
| 4 | Table I, text (chat and math), datasets without a key | new prompts and models of five text settings | 2026-11-21 03:02 | `9be708e8f5d77d28…` | 976806 (2026-11-21 03:15) |
| 5 | Table I, keyed: text and the first image setting | roles of all samples drawn from a secret key; all models trained anew | 2026-11-21 12:05 | `12520ffd47e6fe2a…` | 976880 (2026-11-21 12:16) |
| 6 | Table I, keyed: the other seven image settings | published image picked by a secret key; new guilty models | 2026-11-21 13:01 | `df5960ab4e29adfa…` | 976886 (2026-11-21 13:38) |
| 7 | Table I, text, second key | the six text settings with a new secret key | 2026-11-21 14:31 | `dd378d8533020725…` | 976899 (2026-11-21 14:52) |
| 8 | Table I, text, ten further keys | the six text settings under ten new secret keys; all models trained anew | 2026-12-05 03:57 | `3ca8b8131d9726c3…` | 978825 (2026-12-05 05:27) |
| 9 | False-alarm rate under redrawn keys, text | 50,000 redrawn keys per text dataset; calibration rule | 2026-11-21 20:11 | `b055d3439bcb38ed…` | 976936 (2026-11-21 21:30) |
| 10 | False-alarm rate under redrawn keys, images | 50,000 redrawn keys per image dataset; calibration rule | 2026-11-22 03:17 | `acc5791946ec81f7…` | 976971 (2026-11-22 04:14) |
| 11 | Scale experiment, data | secret seed key, seed rule and data | 2026-11-19 05:40 | `6517eeff3c80f7f4…` | 976521 (2026-11-19 06:22) |
| 12 | Scale experiment, models | models and decision rules | 2026-11-19 07:03 | `a99741e260b040ca…` | 976529 (2026-11-19 07:14) |
| 13 | Other training conditions, images | suspects trained on preprocessed copies, with a lower learning rate or rank, or on fewer images | 2026-11-16 01:44 | `0b7e2fda2f7c0b99…` | 976032 (2026-11-16 02:53) |
| 14 | Views | tests in three views; the base model as the only reference | 2026-11-19 04:51 | `7e2814c6e7bae138…` | 976521 (2026-11-19 06:22) |
| 15 | Twins generated later | twins generated again later with the stored software, and new twins from new secret seeds | 2026-11-20 03:43 | `551eb50e1b2d67e2…` | 976662 (2026-11-20 04:10) |
| 16 | Twins generated on other hardware | twins generated again on another GPU model | 2026-11-20 16:03 | `6fbaa34c2dc1b14a…` | 976735 (2026-11-20 17:17) |

Times are UTC+3. `registered.json` gives every value in full. For row *r*, `proofs/<r>_<name>.ots` stamps the digest
`list_sha256` of the dated list that holds the text's hash, and leads from that digest to the Merkle root of the
Bitcoin block in the last column. The list therefore existed when that block was mined.

## What `verify.py` checks

- **Keys.** Each key file hashes to its registered commitment.
- **Proofs.** Each proof stamps its registered list digest, and its operations lead from that digest to the Merkle
  root of a Bitcoin block at the registered height. With `--online`, the Merkle root and the time of that block are
  read from a public block explorer and compared.

The underlying dated hash lists and full protocol texts from the development archive are available from the authors
upon request.

## Keys

In keyed publication a secret key assigns the roles of every prompt's outputs; the owner commits to the key before
the release and reveals it afterwards ([`twintest/keys.py`](../twintest/keys.py)). The keys of the paper's
experiments are in `keys/`:

| Key file | Experiment | The key assigns | Commitment (SHA-256) | Row |
|---|---|---|---|---|
| `keys/roles_text_key01_and_first_image_setting.key` | Table I: the six text settings (first key) and the first image setting | all eight roles | `8c76c5fce0efadaa…` | 5 |
| `keys/roles_other_image_settings.key` | Table I: the other seven image settings | the six candidates | `7686b184426194a3…` | 6 |
| `keys/roles_text_key02.key` | Table I: the six text settings (second key) | all eight roles | `2803cabd84404678…` | 7 |
| `keys/roles_text_key03.key` to `roles_text_key12.key` | Table I: the six text settings (keys 3 to 12) | all eight roles | ten values in `registered.json` | 8 |
| `keys/seeds_scale_experiment.key` | Scale experiment | every seed (slots 0-7) | `c897551c06bafa23…` | 11 |
| `keys/seeds_later_twins.key` | Twins generated later | the seeds of the new twins (slots 11-15) | `d7f2f17756484c4d…` | 15 |

The last column names the registered study with which the commitment was fixed.

- **Role keys.** With `key = twintest.keys.read_key(<key file>)`, role *r* of prompt *i* of a dataset with label `S`
  went to the output stored at position `twintest.keys.role_permutation(key, S, i)[r]` (role 0 is the published
  sample, roles 1-5 are twins 1-5, roles 6 and 7 are twins 6 and 7); with six candidates,
  `role_permutation(key, S, i, 6)`. The commitment of a role key is the SHA-256 of its 64 hexadecimal characters,
  which is what `python -m twintest.keys commit` prints.
- **Seed keys.** With `key_hex = twintest.keys.read_key_hex(<key file>)`, the generator seed of slot *k* of prompt
  *i* was `twintest.keys.keyed_seed(key_hex, i, k)`. The scale experiment used slots 0-7 (a dataset config with
  `seeds: {key_file: ...}`); the twins generated later are twins 11-15 of the first image dataset (a dataset
  config with `twins: {test: [11, 12, 13, 14, 15]}` and `seeds: {published: 6000000, key_file: ...}`). The
  registered commitment of these two keys is the SHA-256 of the 64 characters followed by a newline.

### The paper's labels

The label `S` of a dataset was the name of its folder in the authors' experiments. A dataset rebuilt with this
repository gets the paper's roles when that label is given to `assign`:

| Dataset (`configs/data/`) | Label `S` | Prompt ids | Key |
|---|---|---|---|
| `t2i_klein` | `t2i_klein_s6` | `0000`, `0001`, ... | `roles_text_key01_and_first_image_setting.key` |
| `t2i_qwen` | `t2i_qwen_s6` | `0000`, `0001`, ... | `roles_other_image_settings.key`, with `--candidates-only` |
| `t2i_krea` | `t2i_krea_s6_g2` | `0000`, `0001`, ... | `roles_other_image_settings.key`, with `--candidates-only` |
| `edit_klein` | `edit_klein_s6` | `0000`, `0001`, ... | `roles_other_image_settings.key`, with `--candidates-only` |
| `edit_qwen` | `edit_qwen_s6` | `0000`, `0001`, ... | `roles_other_image_settings.key`, with `--candidates-only` |
| `chat_qwen` | `text_chat_qwen_s14` | `oa14_0000`, ... (`prepare_text_prompts.py --id-prefix oa14_`) | the twelve text keys |
| `chat_olmo` | `text_chat_olmo_s14` | `oa14_0000`, ... | the twelve text keys |
| `math_qwen` | `text_math_qwen_s7` | `gs7_0000`, ... (`--id-prefix gs7_`) | the twelve text keys |

```bash
python -m twintest.keys assign --source data/chat_qwen --out data/chat_qwen_keyed --label text_chat_qwen_s14 \
    --key-file preregistration/keys/roles_text_key01_and_first_image_setting.key
```

The roles then equal the paper's for every prompt id.

## Checking a proof by other means

`ots verify -d <list_sha256> proofs/<file>.ots` of the
[OpenTimestamps client](https://github.com/opentimestamps/opentimestamps-client) checks a proof against a local
Bitcoin node, and `ots info proofs/<file>.ots` prints its operations.
