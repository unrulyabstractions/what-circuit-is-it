"""Faithfulness score computation functions.

Implements the 2x2 matrix of faithfulness scores:

|                | IN-Circuit Patch     | OUT-Circuit Patch      |
|----------------|----------------------|------------------------|
| DENOISING      | Sufficiency          | Completeness           |
| (run corrupt,  | (recovery -> 1)      | (1 - recovery -> 1)    |
| patch clean)   |                      |                        |
|----------------|----------------------|------------------------|
| NOISING        | Necessity            | Independence           |
| (run clean,    | (disruption -> 1)    | (1 - disruption -> 1)  |
| patch corrupt) |                      |                        |
"""


def compute_recovery(
    y_intervened: float, y_clean: float, y_corrupted: float, clamp: bool = False
) -> float:
    """Raw recovery toward clean: R = (y_intervened - y_corrupted) / (y_clean - y_corrupted).

    Used for denoising experiments where we want output to move toward clean.
    When `clamp=True` (recommended for continuous logit scores), clamps to `[0.0, 1.0]`.
    """
    delta = y_clean - y_corrupted
    if abs(delta) < 1e-10:
        return 0.0
    val = (y_intervened - y_corrupted) / delta
    if clamp:
        return max(0.0, min(1.0, val))
    return val


def compute_disruption(
    y_intervened: float, y_clean: float, y_corrupted: float, clamp: bool = False
) -> float:
    """Raw disruption toward corrupt: D = (y_clean - y_intervened) / (y_clean - y_corrupted).

    Used for noising experiments where we expect output to move away from clean.
    Note: D = 1 - R (disruption and recovery are complements).
    When `clamp=True` (recommended for continuous logit scores), clamps to `[0.0, 1.0]`.
    """
    delta = y_clean - y_corrupted
    if abs(delta) < 1e-10:
        return 0.0
    val = (y_clean - y_intervened) / delta
    if clamp:
        return max(0.0, min(1.0, val))
    return val


def compute_sufficiency_score(
    y_intervened: float, y_clean: float, y_corrupted: float, clamp: bool = False
) -> float:
    """Sufficiency = Denoise In-Circuit -> recovery."""
    return compute_recovery(y_intervened, y_clean, y_corrupted, clamp=clamp)


def compute_completeness_score(
    y_intervened: float, y_clean: float, y_corrupted: float, clamp: bool = False
) -> float:
    """Completeness = Denoise Out-Circuit -> 1 - recovery = disruption."""
    return compute_disruption(y_intervened, y_clean, y_corrupted, clamp=clamp)


def compute_necessity_score(
    y_intervened: float, y_clean: float, y_corrupted: float, clamp: bool = False
) -> float:
    """Necessity = Noise In-Circuit -> disruption."""
    return compute_disruption(y_intervened, y_clean, y_corrupted, clamp=clamp)


def compute_independence_score(
    y_intervened: float, y_clean: float, y_corrupted: float, clamp: bool = False
) -> float:
    """Independence = Noise Out-Circuit -> 1 - disruption = recovery."""
    return compute_recovery(y_intervened, y_clean, y_corrupted, clamp=clamp)
