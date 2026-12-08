"""Text TwinTest: the same exact test for language models.

The generator is an LLM that samples its responses (temperature > 0). A recipe is a prompt; the published response is
one sampled response; the twins are other responses to the same prompt, sampled by the same model with the same
settings. A suspect is a smaller LLM fine-tuned (LoRA) on prompt-response rows. Its loss on a response is its mean
per-token loss on the response given the prompt. From there on everything is shared with the image version: the
calibrated score (twintest/score.py) and the exact permutation test (twintest/test.py).

    data.py    text recipes, prompt sources, other data, training rows, math answer checking
    llm.py     load an LLM, chat formatting, sampling, LoRA fine-tuning, per-token losses
    stages.py  the run.py stages for text configs (task chat or math)
"""
