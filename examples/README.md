# Examples

```bash
python examples/quickstart.py
```

runs the test on the loss tables of two settings of the paper under keyed publication. It needs no GPU and takes a
few seconds.

| Folder | Generator → base model | Prompts | Evaluations per candidate |
|---|---|---|---|
| `flux2_text_to_image/` | FLUX.2 [klein] 9B → FLUX.2 [klein] base 9B | 216 published, 300 unpublished | 16 (2 noise levels × 8 noise draws) |
| `qwen3_chat/` | Qwen3-8B → Qwen3-1.7B | 300 published, 300 unpublished | 1 (mean token loss) |

Each folder holds `losses/<model>.npz` for three guilty models (fine-tuned on the published samples), three
innocent models (fine-tuned the same way on twin 6) and three reference models (fine-tuned on twin 7). A table
stores, for one model, the loss of every candidate of every prompt:

| Array | Shape | Content |
|---|---|---|
| `losses` | (prompts, candidates, evaluations) | the loss of each candidate; candidate 0 is the published sample |
| `candidates` | (candidates,) | the twin number of every column (0 for the published sample) |
| `recipe_ids`, `recipe_index` | (prompts,) | the id and the index of every prompt |
| `splits` | (prompts,) | `A` for published prompts, `B` for unpublished prompts |
| `sigmas`, `sigma_grid`, `noise_seed`, `noise_draws`, `order_seed` | | the scoring settings |

The image tables hold twins 1-6 (twin 6 is used by the dress-rehearsal check) and the text tables twins 1-7.
`twintest.score.load_losses` reads a table, and `twintest.analysis.score_matrix` turns the tables of a suspect and
of the reference models into the score matrix that `twintest.test.twin_test` takes.

The tables are those of the settings `t2i_klein` and `chat_qwen` of `configs/`. Copied to where the `score` stage
writes its tables, they let the last stages of the pipeline run without a GPU:

```bash
mkdir -p outputs/t2i_klein/losses
cp examples/flux2_text_to_image/losses/*.npz outputs/t2i_klein/losses/
python run.py configs/t2i_klein.yaml --stage check    # outputs/t2i_klein/check.json
python run.py configs/t2i_klein.yaml --stage test     # outputs/t2i_klein/tests.json and README.md
```

One table can also be tested from the command line:

```bash
python -m twintest.analysis --suspect examples/qwen3_chat/losses/guilty_1.npz \
    --references examples/qwen3_chat/losses/reference_1.npz examples/qwen3_chat/losses/reference_2.npz \
                 examples/qwen3_chat/losses/reference_3.npz
```
