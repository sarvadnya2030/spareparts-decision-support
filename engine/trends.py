"""
Tool 1 — Trend Analyzer
Builds monthly consumption time series per material and classifies trend direction.
Categories: Increasing | Stable | Declining | No History
"""
import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from utils.constants import (
    CONSUMPTION_TYPES,
    MIN_MONTHS_FOR_TREND,
    TREND_DECLINE_RATIO,
    TREND_INCREASE_RATIO,
    TREND_MIN_PREV_QTY,
)

logger = logging.getLogger(__name__)


class TrendAnalyzer:
    """
    Classifies each material's consumption trend using linear regression.

    Input:
        txn_df — 208,118 transaction rows

    Output trend_df columns:
        Material, trend_label, trend_slope, trend_p_value,
        mean_monthly_consumption, active_months_count
    """

    def __init__(self, txn_df: pd.DataFrame):
        self.txn_df = txn_df

        # Pre-compute monthly consumption in long form once
        cons_df = txn_df[txn_df["Movement Type"].isin(CONSUMPTION_TYPES)].copy()
        cons_df["YearMonth"] = cons_df["Posting Date"].dt.to_period("M")
        self._monthly_long = (
            cons_df
            .groupby(["Material", "YearMonth"])["Qty in Un. of Entry"]
            .apply(lambda x: x.abs().sum())
            .reset_index()
            .rename(columns={"Qty in Un. of Entry": "consumed_qty"})
        )

        # Full 40-month date spine (Oct 2022 – Jan 2026)
        min_p = self._monthly_long["YearMonth"].min()
        max_p = self._monthly_long["YearMonth"].max()
        self._all_periods = pd.period_range(start=min_p, end=max_p, freq="M")

        logger.info(
            "TrendAnalyzer init | %d materials with consumption history | %d monthly periods",
            self._monthly_long["Material"].nunique(),
            len(self._all_periods),
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def analyze_all(
        self,
        master_df: pd.DataFrame,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> pd.DataFrame:
        """
        Classify trend for every material in master_df using period-over-period
        comparison (last 12 months vs prior 12 months).

        This approach is robust for lumpy/intermittent MRO demand where linear
        regression p-values are unreliable due to sparse data.

        Returns: trend_df (len(master_df) rows)
        """
        def _cb(f: float, m: str):
            if progress_callback:
                progress_callback(f, m)

        _cb(0.0, "Building trend comparison table…")

        # Determine period split: last 12 months vs prior 12 months
        max_period  = self._all_periods.max()
        last_12     = pd.period_range(end=max_period, periods=12, freq="M")
        prior_12    = pd.period_range(end=last_12.min() - 1, periods=12, freq="M")

        # Aggregate per material per window
        ml = self._monthly_long.copy()

        last_12_set  = set(last_12.astype(str))
        prior_12_set = set(prior_12.astype(str))
        ml["period_str"] = ml["YearMonth"].astype(str)

        last_qty  = (
            ml[ml["period_str"].isin(last_12_set)]
            .groupby("Material")["consumed_qty"].sum()
            .rename("last_12m")
        )
        prior_qty = (
            ml[ml["period_str"].isin(prior_12_set)]
            .groupby("Material")["consumed_qty"].sum()
            .rename("prior_12m")
        )

        # All materials with any consumption history
        all_cons_mats = ml["Material"].unique()
        trend_base = pd.DataFrame({"Material": all_cons_mats})
        trend_base = (
            trend_base
            .join(last_qty,  on="Material")
            .join(prior_qty, on="Material")
        )
        trend_base["last_12m"]  = trend_base["last_12m"].fillna(0.0)
        trend_base["prior_12m"] = trend_base["prior_12m"].fillna(0.0)

        # Active months count for the No History guard
        active_months = (
            ml.groupby("Material")["consumed_qty"]
            .apply(lambda x: (x > 0).sum())
            .rename("active_months_count")
        )
        trend_base = trend_base.join(active_months, on="Material")
        trend_base["active_months_count"] = trend_base["active_months_count"].fillna(0)

        # Mean monthly consumption
        mean_cons = (
            ml.groupby("Material")["consumed_qty"]
            .mean()
            .rename("mean_monthly_consumption")
        )
        trend_base = trend_base.join(mean_cons, on="Material")

        _cb(0.5, "Classifying trends for %d materials…" % len(trend_base))

        def _label(row):
            active = int(row["active_months_count"])
            prev   = float(row["prior_12m"])
            last   = float(row["last_12m"])

            if active < MIN_MONTHS_FOR_TREND:
                return "No History"

            # Need meaningful prior period to compare against
            if prev < TREND_MIN_PREV_QTY:
                # Prior period had near-zero demand; last period defines direction
                if last >= TREND_MIN_PREV_QTY:
                    return "Increasing"
                return "No History"

            ratio = last / prev
            if ratio <= TREND_DECLINE_RATIO:    # last 12m < 50% of prior 12m
                return "Declining"
            elif ratio >= TREND_INCREASE_RATIO:  # last 12m > 150% of prior 12m
                return "Increasing"
            else:
                return "Stable"

        trend_base["trend_label"] = trend_base.apply(_label, axis=1)
        trend_base["trend_slope"] = trend_base["last_12m"] - trend_base["prior_12m"]
        trend_base = trend_base.rename(columns={
            "last_12m":  "last_12m_qty",
            "prior_12m": "prior_12m_qty",
        })

        # Add materials with no consumption history (not in monthly_long)
        pivot_mats = set(all_cons_mats)
        all_mats   = set(master_df["Material"])
        missing    = all_mats - pivot_mats

        if missing:
            no_hist = pd.DataFrame({
                "Material":                 list(missing),
                "trend_label":              "No History",
                "trend_slope":              np.nan,
                "last_12m_qty":             0.0,
                "prior_12m_qty":            0.0,
                "mean_monthly_consumption": 0.0,
                "active_months_count":      0,
            })
            trend_base = pd.concat([trend_base, no_hist], ignore_index=True)

        _cb(1.0, "Trend analysis complete.")
        logger.info(
            "trend_df: %d rows | %s",
            len(trend_base),
            trend_base["trend_label"].value_counts().to_dict(),
        )
        return trend_base.reset_index(drop=True)

    def get_monthly_series(self, material_id: str) -> pd.DataFrame:
        """
        Returns monthly consumption series for a single material.
        Used by Material Detail page for the time-series chart.
        Columns: [YearMonth (str), consumed_qty]
        """
        mat_rows = self._monthly_long[self._monthly_long["Material"] == material_id]
        if mat_rows.empty:
            return pd.DataFrame({"YearMonth": [], "consumed_qty": []})

        series = (
            mat_rows
            .set_index("YearMonth")["consumed_qty"]
            .reindex(self._all_periods, fill_value=0.0)
            .reset_index()
        )
        series["YearMonth"] = series["YearMonth"].astype(str)
        return series

    # (period-over-period classification is now fully vectorised inside analyze_all)
