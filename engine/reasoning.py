"""
Tool 1 — Reasoning Engine
Applies deterministic rule-based logic to derive explanation codes per material.
A material can have 0 to 6 reason codes. All rules are vectorised and auditable.
"""
import logging
from typing import Callable, Optional

import pandas as pd

from utils.constants import (
    DORMANT_DAYS,
    OVERSTOCK_MONTHS,
    EMERGENCY_MAX_EVENTS,
    EMERGENCY_MIN_DAYS,
    REASON_NEVER_USED,
    REASON_GHOST_MATERIAL,
    REASON_LONG_DORMANT,
    REASON_DECLINING_TREND,
    REASON_DUPLICATE,
    REASON_OVERSTOCK,
    REASON_EMERGENCY_ONLY,
    ALL_REASONS,
)

logger = logging.getLogger(__name__)

# Sentinel from evidence module (materials with no history)
_NO_EVENT_DAYS = 9999


class ReasoningEngine:
    """
    Merges all upstream DataFrames and applies 6 vectorised rules.

    Inputs:
        master_df   — 50,119 rows (with forecast columns)
        evidence_df — from EvidenceExtractor
        trend_df    — from TrendAnalyzer
        family_df   — from DuplicateDetector

    Output reasons_df adds to the merged frame:
        reasons:      list[str]   (list of REASON_* codes)
        is_flagged:   bool
        reason_count: int
    """

    def __init__(
        self,
        master_df:   pd.DataFrame,
        evidence_df: pd.DataFrame,
        trend_df:    pd.DataFrame,
        family_df:   pd.DataFrame,
    ):
        # Merge all inputs
        self.df = (
            master_df
            .merge(evidence_df, on="Material", how="left")
            .merge(trend_df,    on="Material", how="left")
            .merge(family_df,   on="Material", how="left")
        )

        # Fill essential numerics to safe defaults
        self.df["consumption_event_count"]      = self.df["consumption_event_count"].fillna(0)
        self.df["days_since_last_consumption"]  = self.df["days_since_last_consumption"].fillna(_NO_EVENT_DAYS)
        self.df["stock_balance"]                = self.df["stock_balance"].fillna(0.0)
        self.df["Monthly_Forecast"]             = self.df["Monthly_Forecast"].fillna(0.0)
        self.df["trend_label"]                  = self.df["trend_label"].fillna("No History")
        self.df["is_duplicate_flag"]            = self.df["is_duplicate_flag"].fillna(False)
        self.df["family_id"]                    = self.df["family_id"].fillna("")
        self.df["family_size"]                  = self.df["family_size"].fillna(1).astype(int)

        logger.info("ReasoningEngine working_df: %d rows", len(self.df))

    # ── Public API ────────────────────────────────────────────────────────────

    def apply_all_rules(
        self, progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> pd.DataFrame:
        """
        Apply all 6 rules, collect reasons, and return reasons_df.
        """
        def _cb(f: float, m: str):
            if progress_callback:
                progress_callback(f, m)

        _cb(0.0, "Applying reasoning rules…")

        # Boolean masks per rule
        masks = {
            REASON_NEVER_USED:      self._rule_never_used(),
            REASON_GHOST_MATERIAL:  self._rule_ghost_material(),
            REASON_LONG_DORMANT:    self._rule_long_dormant(),
            REASON_DECLINING_TREND: self._rule_declining_trend(),
            REASON_DUPLICATE:       self._rule_duplicate(),
            REASON_OVERSTOCK:       self._rule_overstock(),
            REASON_EMERGENCY_ONLY:  self._rule_emergency_only(),
        }

        _cb(0.7, "Assembling reason lists…")
        out = self.df.copy()

        # Initialise reasons as empty lists
        out["reasons"] = [[] for _ in range(len(out))]

        for reason_code, mask in masks.items():
            out.loc[mask, "reasons"] = out.loc[mask, "reasons"].apply(
                lambda r: r + [reason_code]
            )
            flagged_count = int(mask.sum())
            logger.info("Rule %-30s → %d materials flagged", reason_code, flagged_count)

        out["reason_count"] = out["reasons"].apply(len)
        out["is_flagged"]   = out["reason_count"] > 0

        _cb(1.0, "Reasoning complete.")
        logger.info(
            "reasons_df: %d flagged out of %d materials",
            out["is_flagged"].sum(),
            len(out),
        )
        return out.reset_index(drop=True)

    # ── Rule methods (each returns boolean pd.Series) ─────────────────────────

    def _rule_never_used(self) -> pd.Series:
        """
        Dead stock: material has NEVER been consumed AND has positive stock balance.
        These are materials sitting in the warehouse with zero demand signal.
        Stock > 0 is required — otherwise there is nothing to act on.
        """
        return (
            (self.df["consumption_event_count"] == 0) &
            (self.df["stock_balance"] > 0)
        )

    def _rule_ghost_material(self) -> pd.Series:
        """
        Ghost in SAP master: material exists in master list but has never been
        consumed AND has zero/negative stock balance (nothing physically in warehouse).
        Lower urgency than NEVER_USED — these are data quality issues, not stock issues.
        """
        return (
            (self.df["consumption_event_count"] == 0) &
            (self.df["stock_balance"] <= 0)
        )

    def _rule_long_dormant(self) -> pd.Series:
        """
        Material was consumed before but not in the last DORMANT_DAYS (730) days.
        Distinct from NEVER_USED — there is a historical signal, just very old.
        """
        return (
            (self.df["days_since_last_consumption"] > DORMANT_DAYS) &
            (self.df["consumption_event_count"] > 0)
        )

    def _rule_declining_trend(self) -> pd.Series:
        """
        Statistically significant declining consumption trend AND positive stock.
        Stock sitting while demand is falling = increasing overstock risk.
        """
        return (
            (self.df["trend_label"] == "Declining") &
            (self.df["stock_balance"] > 0)
        )

    def _rule_duplicate(self) -> pd.Series:
        """
        Material belongs to a family where at least one member is ACTIVE
        (consumed within last 365 days) AND at least one member is DORMANT.
        Flag only the DORMANT members of such mixed families.

        Logic:
            1. Active = days_since_last_consumption <= 365
            2. For each family_id: has_active AND has_dormant → mixed family
            3. Flag: is_in_mixed_family AND NOT active
        """
        df = self.df

        # Only consider real families (not singletons)
        family_members = df[df["is_duplicate_flag"] & (df["family_id"] != "")]

        if family_members.empty:
            return pd.Series(False, index=df.index)

        active_mask = df["days_since_last_consumption"] <= 365

        # For each family: check if it has at least one active member
        active_families = set(
            family_members.loc[
                family_members["Material"].isin(df.loc[active_mask, "Material"]),
                "family_id"
            ]
        )

        # Flag: in a family that has active members, but this material itself is not active
        in_active_family = df["family_id"].isin(active_families) & (df["family_id"] != "")
        return in_active_family & ~active_mask

    def _rule_overstock(self) -> pd.Series:
        """
        Stock balance exceeds OVERSTOCK_MONTHS (24) × monthly forecast.
        Only applies where a forecast exists (Monthly_Forecast > 0).
        Materials without forecast are excluded (safe default).
        """
        return (
            (self.df["Monthly_Forecast"] > 0) &
            (self.df["stock_balance"] > self.df["Monthly_Forecast"] * OVERSTOCK_MONTHS) &
            (self.df["stock_balance"] > 0)
        )

    def _rule_emergency_only(self) -> pd.Series:
        """
        Material used ≤ EMERGENCY_MAX_EVENTS times, last use > EMERGENCY_MIN_DAYS ago,
        AND has positive stock.
        Threshold tightened to 365 days (1 year) to avoid over-flagging slow movers.
        Stock > 0 required — zero-stock emergency parts have nothing to act on.
        """
        return (
            (self.df["consumption_event_count"] > 0) &
            (self.df["consumption_event_count"] <= EMERGENCY_MAX_EVENTS) &
            (self.df["days_since_last_consumption"] >= EMERGENCY_MIN_DAYS) &
            (self.df["stock_balance"] > 0)
        )
