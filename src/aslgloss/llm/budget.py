"""Hard spend cap for paid-API runs.

`run_experiment.py` already records per-call cost, but nothing stopped a run once it was
going — a bad config (large n_examples, an expensive snapshot, a retry storm) could spend
far more than intended before anyone noticed. BudgetGuard makes the cap explicit and
enforced: the run stops mid-loop and keeps its partial results rather than overspending.

Note there is NO free tier for the OpenAI API. The "free daily tokens" programme requires
opting into sharing your prompts and completions with OpenAI for model training, which is
incompatible with the ASLLRP / Sign Bank licences (research-education, non-commercial, no
redistribution). Budget for real spend instead — see docs/decision_log.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    """Raised when a run's accumulated cost passes its cap."""


@dataclass
class BudgetGuard:
    """Track spend against a hard ceiling.

    `max_usd <= 0` disables enforcement (used for local/open-model runs, where every call
    costs 0.0 anyway). Callers report each call's cost via `add`, which raises
    BudgetExceeded once the ceiling is passed.
    """

    max_usd: float
    spent_usd: float = field(default=0.0)
    n_calls: int = field(default=0)

    @property
    def enforced(self) -> bool:
        return self.max_usd > 0

    @property
    def remaining_usd(self) -> float:
        return max(self.max_usd - self.spent_usd, 0.0) if self.enforced else float("inf")

    def add(self, usd: float) -> None:
        """Record one call's cost; raise BudgetExceeded if that puts us over the cap."""
        self.spent_usd += usd
        self.n_calls += 1
        if self.enforced and self.spent_usd > self.max_usd:
            raise BudgetExceeded(
                f"budget cap ${self.max_usd:.2f} exceeded after {self.n_calls} calls "
                f"(spent ${self.spent_usd:.4f}). Partial results kept; raise --max-cost-usd "
                f"to continue."
            )

    def project(self, remaining_items: int) -> float:
        """Extrapolate total spend if the observed per-item rate holds for the rest of the run."""
        if self.n_calls == 0:
            return self.spent_usd
        per_item = self.spent_usd / self.n_calls
        return self.spent_usd + per_item * remaining_items

    def check_projection(self, remaining_items: int) -> str | None:
        """Warn if the current rate projects past the cap. Returns a message, or None."""
        if not self.enforced:
            return None
        projected = self.project(remaining_items)
        if projected > self.max_usd:
            return (
                f"projected ${projected:.2f} for the full run exceeds the "
                f"${self.max_usd:.2f} cap (spent ${self.spent_usd:.4f} so far)"
            )
        return None
