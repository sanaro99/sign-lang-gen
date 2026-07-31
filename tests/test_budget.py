"""BudgetGuard: the hard spend cap that stops a paid run before it overspends."""
import pytest

from aslgloss.llm import BudgetExceeded, BudgetGuard


def test_accumulates_until_cap_then_raises():
    g = BudgetGuard(max_usd=1.0)
    g.add(0.4)
    g.add(0.4)
    assert g.spent_usd == pytest.approx(0.8)
    assert g.n_calls == 2
    with pytest.raises(BudgetExceeded, match="budget cap"):
        g.add(0.4)


def test_exactly_at_cap_is_allowed():
    """The cap is a ceiling, not a threshold — landing on it is not an overspend."""
    g = BudgetGuard(max_usd=1.0)
    g.add(1.0)
    assert g.remaining_usd == 0.0


def test_zero_cap_disables_enforcement():
    """Local/open-model runs report 0.0 per call and should never be capped."""
    g = BudgetGuard(max_usd=0.0)
    for _ in range(1000):
        g.add(1.0)
    assert not g.enforced
    assert g.remaining_usd == float("inf")
    assert g.check_projection(10_000) is None


def test_project_extrapolates_observed_rate():
    g = BudgetGuard(max_usd=100.0)
    g.add(0.02)
    assert g.project(remaining_items=99) == pytest.approx(2.0)


def test_project_without_calls_returns_spent():
    assert BudgetGuard(max_usd=5.0).project(remaining_items=100) == 0.0


def test_check_projection_warns_only_when_over_cap():
    g = BudgetGuard(max_usd=1.0)
    g.add(0.05)
    assert g.check_projection(remaining_items=9) is None        # projects $0.50
    assert "exceeds" in g.check_projection(remaining_items=99)  # projects $5.00
