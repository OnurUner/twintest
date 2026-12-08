"""TwinTest: an exact test of whether a model was fine-tuned on published generated data.

The owner of a generated dataset keeps, for every prompt, the other outputs of the same generator call with other
random seeds: the twins of the published sample. A suspect that never trained on the published samples cannot prefer
them to their twins, so comparing its loss on both gives an exact permutation test.

    score.py       calibrated familiarity scores from the losses of the suspect and of reference models
    test.py        the exact permutation test, the multi-view test, the detection score
    planning.py    how many prompts a test needs, and the dress-rehearsal check
    keys.py        keyed publication: a secret key picks the published sample; keyed seeds
    analysis.py    the test stage of the pipeline: loss tables in, test results out
    data.py, config.py, generators/, suspects/, text/, formats.py, blindcheck.py
                   the pipeline that generates candidates, trains guilty, innocent and reference models and
                   computes their losses (run.py)
"""

__version__ = "1.0.0"
