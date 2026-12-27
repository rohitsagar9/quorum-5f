"""Equal-weight composite decision engine with plain-English attribution."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.factors import FACTOR_COLUMNS

FACTOR_LABELS: dict[str, str] = {
    "f1_rel_strength": "Relative Strength",
    "f2_trend": "Trend",
    "f3_pullback": "Pullback",
    "f4_fear": "Market Fear",
    "f5_delivery": "Delivery Conviction",
}


@dataclass(frozen=True)
class Decision:
    action: str
    composite: float
    rule: str
    reason: str


def compute_composite(
    factors_df: pd.DataFrame, active_cols: list[str] | None = None
) -> pd.Series:
    """Equal-weight mean across active factors; requires all active factors non-NaN."""
    cols = active_cols or FACTOR_COLUMNS
    sub = factors_df[cols]
    valid_all = sub.notna().all(axis=1)
    return sub.mean(axis=1).where(valid_all)


def calibrate_thresholds(
    train_composite: pd.Series, entry_pct: float = 70.0, exit_pct: float = 50.0
) -> tuple[float, float]:
    """Compute entry and exit thresholds from training composite quantiles."""
    valid = train_composite.dropna()
    if valid.empty:
        raise ValueError("Cannot calibrate thresholds on empty training composite series.")
    return (
        float(valid.quantile(entry_pct / 100.0)),
        float(valid.quantile(exit_pct / 100.0)),
    )


def _format_top_drivers(
    scores: dict[str, float], positive: bool = True, limit: int = 2
) -> str:
    items = sorted(scores.items(), key=lambda kv: kv[1], reverse=positive)
    chosen = [kv for kv in items if (kv[1] > 0 if positive else kv[1] < 0)][:limit]
    if not chosen:
        chosen = items[:limit]
    return ", ".join(f"{FACTOR_LABELS.get(k, k)} ({v:+.2f})" for k, v in chosen)


def decide_action(
    scores: dict[str, float],
    composite: float,
    in_position: bool,
    entry_threshold: float,
    exit_threshold: float,
    entry_block_reason: str | None = None,
) -> Decision:
    """Map day t factor state to tomorrow's order decision."""
    if pd.isna(composite):
        return Decision(
            action="HOLD" if in_position else "STAY OUT",
            composite=float("nan"),
            rule="WARMUP",
            reason="Warmup period; waiting for 252-day factor history.",
        )

    if in_position:
        if composite < exit_threshold:
            return Decision(
                action="SELL",
                composite=composite,
                rule="COMPOSITE_EXIT",
                reason=f"Composite {composite:+.3f} < exit threshold {exit_threshold:+.3f}; dragged by {_format_top_drivers(scores, positive=False)}.",
            )
        return Decision(
            action="HOLD",
            composite=composite,
            rule="HOLD_SIGNAL",
            reason=f"Composite {composite:+.3f} >= exit threshold {exit_threshold:+.3f}; staying long led by {_format_top_drivers(scores, positive=True)}.",
        )

    if composite >= entry_threshold:
        if entry_block_reason:
            return Decision(
                action="STAY OUT",
                composite=composite,
                rule="RISK_BLOCKED",
                reason=f"Composite {composite:+.3f} >= entry threshold {entry_threshold:+.3f}, but blocked: {entry_block_reason}.",
            )
        return Decision(
            action="BUY",
            composite=composite,
            rule="COMPOSITE_ENTRY",
            reason=f"Composite {composite:+.3f} >= entry threshold {entry_threshold:+.3f}; driven by {_format_top_drivers(scores, positive=True)}.",
        )

    return Decision(
        action="STAY OUT",
        composite=composite,
        rule="BELOW_ENTRY",
        reason=f"Composite {composite:+.3f} < entry threshold {entry_threshold:+.3f}; held back by {_format_top_drivers(scores, positive=False)}.",
    )
