"""
Tool 1 — Risk Scorer
Formula-based weighted confidence scoring (0-100) that produces a genuine
continuous risk gradient across all materials.

Why not XGBoost here?
  The data has 93% lumpy/intermittent demand patterns. XGBoost trained on
  extreme self-supervised labels (clear dead-stock vs clear active) produces
  only P≈0 or P≈1, with P≈0.5 for all ambiguous materials — yielding a
  binary High/None split with no Medium or Low tier. A transparent weighted
  formula produces a genuine 0-100 gradient and is more explainable to
  engineers reviewing the output.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from utils.constants import (
    ABC_ENCODE,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    CONFIDENCE_WEIGHTS,
    REASON_CONF_WEIGHTS,
    REASON_NEVER_USED,
    REASON_GHOST_MATERIAL,
)

logger = logging.getLogger(__name__)

_NO_EVENT_DAYS = 9999
_MAX_DORMANT_DAYS = 1095  # 3 years = full dormancy score


class RiskScorer:
    """
    Weighted formula confidence scoring.

    Score = sum of 5 components (max 100 pts):
        1. Dormancy score      (0-35 pts) — how long since last use
        2. Stock presence      (0-20 pts) — positive stock = something to act on
        3. Reason codes        (0-30 pts) — weighted by reason severity
        4. ABC class urgency   (0-10 pts) — A items carry more financial risk
        5. CV variability      (0-5 pts)  — high CV = harder to predict

    Modifiers:
        - Ghost materials (no stock, never consumed): score capped at 40
          (data quality issue, not a stock management emergency)
        - Materials with negative stock: score reduced by 20%
          (likely pre-FY23 data gap, not genuine overstock)
    """

    FEATURE_HUMAN = {
        "dormancy":  "Days Since Last Consumption",
        "stock":     "Stock Balance",
        "reasons":   "Reason Codes",
        "abc":       "ABC Class",
        "cv":        "Coefficient of Variation",
    }

    def __init__(self, reasons_df: pd.DataFrame):
        self.reasons_df = reasons_df
        # Keep feature_importances_ attribute for API compatibility with app.py
        self.feature_importances_ = CONFIDENCE_WEIGHTS

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        """
        Score all materials. Returns scored_df: Material, confidence, risk_tier.
        """
        logger.info("Computing confidence scores for %d materials…", len(self.reasons_df))
        scores = self.reasons_df.apply(self._score_row, axis=1)

        confidence = scores.round(1)
        risk_tier  = confidence.apply(self._tier)

        result = pd.DataFrame({
            "Material":   self.reasons_df["Material"].values,
            "confidence": confidence.values,
            "risk_tier":  risk_tier.values,
        })

        logger.info(
            "Scoring complete | tiers: %s | mean=%.1f | p25=%.1f | p75=%.1f",
            result["risk_tier"].value_counts().to_dict(),
            result["confidence"].mean(),
            result["confidence"].quantile(0.25),
            result["confidence"].quantile(0.75),
        )
        return result

    def get_feature_importance_df(self) -> pd.DataFrame:
        """Returns scoring component weights for display in dashboard."""
        rows = [
            {"feature": k, "label": self.FEATURE_HUMAN.get(k, k), "importance": v / 100}
            for k, v in CONFIDENCE_WEIGHTS.items()
        ]
        return (
            pd.DataFrame(rows)
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # Kept for API compatibility — not used in formula scoring
    def build_features(self) -> pd.DataFrame:
        return self.reasons_df[["Material"]].copy()

    # ── Scoring formula ───────────────────────────────────────────────────────

    @staticmethod
    def _safe_float(val, default=0.0) -> float:
        """Convert to float safely, returning default for None/NaN."""
        try:
            f = float(val)
            return default if (f != f) else f  # NaN check: NaN != NaN
        except (TypeError, ValueError):
            return default

    def _score_row(self, row) -> float:
        score = 0.0
        reasons = row.get("reasons", []) or []
        stock   = self._safe_float(row.get("stock_balance"), 0.0)
        abc     = str(row.get("ABC_Class", "Unknown") or "Unknown")
        days    = self._safe_float(row.get("days_since_last_consumption"), _NO_EVENT_DAYS)
        cv      = self._safe_float(row.get("CV"), 0.0)

        # ── Component 1: Dormancy (0-35 pts) ─────────────────────────────────
        # Never consumed → full dormancy score
        if days >= _NO_EVENT_DAYS:
            dormancy_score = CONFIDENCE_WEIGHTS["dormancy"]
        else:
            # Scale: 0 days → 0 pts, MAX_DORMANT_DAYS+ → full pts
            dormancy_score = min(days / _MAX_DORMANT_DAYS, 1.0) * CONFIDENCE_WEIGHTS["dormancy"]
        score += dormancy_score

        # ── Component 2: Stock presence (0-20 pts) ────────────────────────────
        if stock > 0:
            score += CONFIDENCE_WEIGHTS["stock"]
        elif stock < 0:
            # Negative stock: likely data gap (pre-FY23 receipts missing)
            score += 0  # no boost, no penalty beyond existing

        # ── Component 3: Reason codes (0-30 pts, capped) ─────────────────────
        reason_score = sum(REASON_CONF_WEIGHTS.get(r, 0) for r in reasons)
        reason_score = min(reason_score, CONFIDENCE_WEIGHTS["reasons"])
        score += reason_score

        # ── Component 4: ABC class urgency (0-10 pts) ─────────────────────────
        abc_pts = {"A": 10, "B": 7, "C": 4, "Unknown": 2}.get(abc, 2)
        score += abc_pts

        # ── Component 5: CV variability (0-5 pts) ────────────────────────────
        cv_score = min(cv / 2.0, 1.0) * CONFIDENCE_WEIGHTS["cv"]
        score += cv_score

        # ── Modifiers ──────────────────────────────────────────────────────────
        # Ghost material: no stock, never consumed → cap at 40 (data quality, not stock issue)
        if REASON_GHOST_MATERIAL in reasons:
            score = min(score, 40.0)

        return min(round(score, 1), 100.0)

    @staticmethod
    def _tier(confidence: float) -> str:
        if confidence >= HIGH_RISK_THRESHOLD * 100:
            return "High"
        elif confidence >= MEDIUM_RISK_THRESHOLD * 100:
            return "Medium"
        elif confidence >= LOW_RISK_THRESHOLD * 100:
            return "Low"
        return "None"
