"""Planning the number of prompts (Section II-D of the paper).

For a guilty model with average per-prompt signal mu, the detection score z is roughly normal with mean
mu * sqrt(n) and standard deviation near one. The test at level alpha needs z >= Phi^-1(1 - alpha), so a detection
probability P_D requires

    mu * sqrt(n) >= Phi^-1(1 - alpha) + Phi^-1(P_D)                                          (Eq. 3)

With alpha = 0.001 and P_D = 0.998 the right-hand side is 3.090 + 2.878 = 5.968 (the constant the paper uses).

The number of prompts n is fixed before any guilty model is trained and before anything is tested:

    1. Pilot.   Pilot models (guilty models on separate prompts) give their smallest signal mu_pilot.
    2. Count.   n_0 = max(100, ceil((5.968 / (0.8 mu_pilot))^2)) and n_plan = ceil(n_0 / 0.8^2): two 20% safety
                margins, one for the spread between training seeds and one for new prompts. n is n_plan rounded up
                to a multiple of 12 and at most the number of prompts available.
    3. Check.   A dress rehearsal on the published prompts: check models are trained on twin 6 and tested with
                twin 6 treated as the published sample among seven candidates (score.py, test.py). Every check
                model must reach z >= 5.968.
    4. Enlarge. If the smallest check score z* is below 5.968, n is enlarged once to ceil(n (5.968 / (0.8 z*))^2),
                the check models are trained again and re-checked.

No step looks at which candidate was published, so the false-alarm bound of the test is not affected.
"""

from __future__ import annotations

import math
from fractions import Fraction
from statistics import NormalDist

ALPHA = 1e-3  # level of the test
POWER = 0.998  # detection probability the plan aims at for one guilty model
Z_REQUIRED = 5.968  # Phi^-1(1 - ALPHA) + Phi^-1(POWER), rounded as in the paper
MARGIN = 0.8  # each safety margin keeps 80% of the signal
FLOOR = 100  # never plan fewer prompts than this
BLOCK = 12  # prompt counts are multiples of 12 (whole training batches, balanced edit types, an exact 15% share)


def z_required(alpha: float = ALPHA, power: float = POWER) -> float:
    """The right-hand side of Eq. 3: the mean detection score that reaches level alpha with probability `power`."""
    normal = NormalDist()
    return normal.inv_cdf(1 - alpha) + normal.inv_cdf(power)


def required_prompts(mu: float, z: float = Z_REQUIRED) -> int | None:
    """n_req(mu) = ceil((z / mu)^2): the prompts a guilty model with signal mu needs (None if mu is not positive)."""
    if not mu > 0:
        return None
    return math.ceil((z / mu) ** 2)


def detection_probability(mu: float, n: int, alpha: float = ALPHA) -> float:
    """The probability that a guilty model with signal mu is flagged on n prompts (normal approximation)."""
    normal = NormalDist()
    return normal.cdf(mu * math.sqrt(n) - normal.inv_cdf(1 - alpha))


def planned_prompts(mu_pilot: float, z: float = Z_REQUIRED, margin: float = MARGIN, floor: int = FLOOR) -> dict:
    """Step 2: n_0 and n_plan from the smallest signal of the pilot models.

    Returns {"n_0", "n_plan"}; both are None when the pilot signal is not positive (no finite count exists).
    """
    if not mu_pilot > 0:
        return {"n_0": None, "n_plan": None}
    n_0 = max(math.ceil((z / (margin * mu_pilot)) ** 2), floor)
    return {"n_0": n_0, "n_plan": math.ceil(n_0 / Fraction(str(margin)) ** 2)}


def round_up(n: int, block: int = BLOCK) -> int:
    """n rounded up to a multiple of `block`."""
    return int(math.ceil(n / block) * block)


def prompt_count(n_plan: int, available: int, block: int = BLOCK) -> int:
    """The number of prompts to publish and test: n_plan rounded up to a multiple of `block`, at most `available`.

    Settings that share one dataset take the largest n_plan among them.
    """
    return min(available, round_up(n_plan, block))


def check_passes(z_check: list[float], z: float = Z_REQUIRED) -> bool:
    """Step 3: the dress-rehearsal check passes if every check model reaches the required detection score."""
    return min(z_check) >= z


def enlarged_count(n: int, z_star: float, available: int | None = None, z: float = Z_REQUIRED, margin: float = MARGIN,
                   block: int = BLOCK) -> int | None:
    """Step 4: the prompt count after one enlargement, from the smallest check score z_star at the current n:
    ceil(n (z / (margin z_star))^2), rounded up to a multiple of `block` and at most `available` (None: no limit).

    A check score that is not positive gives no finite count: the result is then `available`.
    """
    if not z_star > 0:
        return available
    target = round(z / margin, 10)  # 7.46 for the paper's constants
    needed = round_up(math.ceil(n * (target / z_star) ** 2), block)
    return needed if available is None else min(available, needed)
