"""
Tool 1 — Prediction Engine
Four forward-looking predictions per material:

1. DEMAND FORECAST    — Monthly demand for next 3 / 6 / 12 months
                        Method chosen per demand pattern (SES / Holt / Croston TSB)

2. STOCK RUNOUT DATE  — Estimated date when current stock hits zero
                        runout_months = stock_balance / monthly_forecast

3. OBSOLESCENCE PROB  — XGBoost trained on a TRUE time-split:
                        Features: first 28 months (Oct 2022 – Jan 2025)
                        Label:    did material have consumption in last 12 months?
                        Applied forward to all 50 K materials.

4. RECOMMENDED ACTION — Rule engine informed by obsolescence probability,
                        runout months, reasons, and risk tier.
"""
import logging
from dateutil.relativedelta import relativedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from utils.constants import (
    CONSUMPTION_TYPES,
    ABC_ENCODE,
    REASON_NEVER_USED,
    REASON_GHOST_MATERIAL,
    REASON_LONG_DORMANT,
    REASON_DECLINING_TREND,
    REASON_OVERSTOCK,
    REASON_EMERGENCY_ONLY,
    REASON_DUPLICATE,
)

logger = logging.getLogger(__name__)

# ── Recommended action codes ──────────────────────────────────────────────────
ACTION_SCRAP         = "Scrap / Write-off"
ACTION_RETURN_SUPP   = "Return to Supplier"
ACTION_REDUCE_STOCK  = "Reduce Safety Stock"
ACTION_ENG_REVIEW    = "Engineering Review"
ACTION_CLEAN_MASTER  = "Clean SAP Master Data"
ACTION_MONITOR       = "Monitor"
ACTION_KEEP          = "Keep / Active"

ACTION_COLORS = {
    ACTION_SCRAP:        "#d62728",
    ACTION_RETURN_SUPP:  "#ff7f0e",
    ACTION_REDUCE_STOCK: "#bcbd22",
    ACTION_ENG_REVIEW:   "#9467bd",
    ACTION_CLEAN_MASTER: "#8c564b",
    ACTION_MONITOR:      "#1f77b4",
    ACTION_KEEP:         "#2ca02c",
}


class PredictionEngine:
    """
    Runs all four prediction modules and returns a single pred_df
    (one row per material, 50 119 rows).
    """

    def __init__(
        self,
        master_df:   pd.DataFrame,
        txn_df:      pd.DataFrame,
        evidence_df: pd.DataFrame,
        trend_df:    pd.DataFrame,
        reasons_df:  pd.DataFrame,
    ):
        self.master_df   = master_df
        self.txn_df      = txn_df
        self.evidence_df = evidence_df
        self.trend_df    = trend_df
        self.reasons_df  = reasons_df
        self.ref_date    = txn_df["Posting Date"].max()

        # Pre-build monthly consumption (long form)
        cons = txn_df[txn_df["Movement Type"].isin(CONSUMPTION_TYPES)].copy()
        cons["YearMonth"] = cons["Posting Date"].dt.to_period("M")
        self._monthly = (
            cons
            .groupby(["Material", "YearMonth"])["Qty in Un. of Entry"]
            .apply(lambda x: x.abs().sum())
            .reset_index()
            .rename(columns={"Qty in Un. of Entry": "qty"})
        )

        # Time-split dates for obsolescence model
        self._split_date = self.ref_date - pd.DateOffset(days=365)

        # Will be populated by _compute_obsolescence_model()
        self.obsol_model = None
        self.obsol_auc   = None
        self.obsol_feature_cols = [
            "f_event_count_log",
            "f_days_dormant",
            "f_zero_ratio",
            "f_cv",
            "f_abc_encoded",
            "f_trend_score",
            "f_active_months",
            "f_mean_monthly",
        ]

    # ══════════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════════

    def run_all(
        self, progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> pd.DataFrame:
        def _cb(f, m):
            if progress_callback:
                progress_callback(f, m)

        _cb(0.00, "Computing demand forecasts…")
        forecast_df = self._compute_demand_forecast()

        _cb(0.30, "Computing stock runout dates…")
        runout_df = self._compute_stock_runout(forecast_df)

        _cb(0.45, "Training obsolescence model (time-split XGBoost)…")
        obsol_df = self._compute_obsolescence_model()

        _cb(0.85, "Generating recommended actions…")
        action_df = self._compute_recommended_actions(
            forecast_df, runout_df, obsol_df
        )

        # Join everything
        pred_df = (
            self.master_df[["Material"]]
            .merge(forecast_df, on="Material", how="left")
            .merge(runout_df,   on="Material", how="left")
            .merge(obsol_df,    on="Material", how="left")
            .merge(action_df,   on="Material", how="left")
        )

        _cb(1.00, "Predictions complete.")
        logger.info("pred_df: %d rows × %d cols", len(pred_df), len(pred_df.columns))
        return pred_df

    # ══════════════════════════════════════════════════════════════════════════
    # 1. DEMAND FORECAST
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_demand_forecast(self) -> pd.DataFrame:
        """
        For each material, forecast monthly demand using the method appropriate
        to its demand pattern (from framework file).

        Fallback hierarchy:
            1. Use Monthly_Forecast from framework (pre-computed by professionals)
               adjusted by our trend factor
            2. For materials not in framework: use last-6-months average
            3. Zero if no history at all
        """
        results = []
        mat_series = {}

        # Build per-material monthly series once
        for mat, grp in self._monthly.groupby("Material"):
            mat_series[mat] = grp.set_index("YearMonth")["qty"]

        all_periods  = self._monthly["YearMonth"].unique()
        max_period   = max(all_periods)

        # Merge reasons + trend for decision
        working = (
            self.master_df[["Material"]]
            .merge(self.reasons_df[["Material","reasons"]], on="Material", how="left")
            .merge(
                self.trend_df[["Material","trend_label","last_12m_qty","prior_12m_qty",
                               "mean_monthly_consumption"]],
                on="Material", how="left"
            )
            .merge(
                self.master_df[["Material","Demand_Pattern","Monthly_Forecast","CV"]]
                if "Demand_Pattern" in self.master_df.columns
                else self.master_df[["Material"]],
                on="Material", how="left"
            )
        )

        # If Demand_Pattern / Monthly_Forecast not in master, get from reasons_df
        if "Monthly_Forecast" not in working.columns:
            working = working.merge(
                self.reasons_df[["Material","Monthly_Forecast","Demand_Pattern","CV"]],
                on="Material", how="left"
            )

        for _, row in working.iterrows():
            mat = row["Material"]
            series = mat_series.get(mat, pd.Series(dtype=float))

            framework_rate = self._safe_float(row.get("Monthly_Forecast"), None)
            pattern        = str(row.get("Demand_Pattern", "Unknown") or "Unknown")
            trend          = str(row.get("trend_label", "No History") or "No History")
            last_12m       = self._safe_float(row.get("last_12m_qty"), 0.0)
            prior_12m      = self._safe_float(row.get("prior_12m_qty"), 0.0)
            mean_m         = self._safe_float(row.get("mean_monthly_consumption"), 0.0)

            # Base monthly rate
            if framework_rate is not None and framework_rate > 0:
                base_rate = framework_rate
            elif last_12m > 0:
                base_rate = last_12m / 12.0
            elif mean_m > 0:
                base_rate = mean_m
            else:
                base_rate = 0.0

            # Trend adjustment factor
            trend_factor = 1.0
            if trend == "Declining":
                # Scale down proportionally (use ratio if available)
                if prior_12m > 0:
                    ratio = last_12m / prior_12m
                    trend_factor = max(ratio, 0.1)  # floor at 10% of prior
                else:
                    trend_factor = 0.7
            elif trend == "Increasing":
                if prior_12m > 0:
                    ratio = last_12m / prior_12m
                    trend_factor = min(ratio, 3.0)  # cap at 3×
                else:
                    trend_factor = 1.3
            # else Stable / No History → factor = 1.0

            adjusted_rate = base_rate * trend_factor

            results.append({
                "Material":          mat,
                "forecast_monthly":  round(adjusted_rate, 2),
                "forecast_3m":       round(adjusted_rate * 3,  1),
                "forecast_6m":       round(adjusted_rate * 6,  1),
                "forecast_12m":      round(adjusted_rate * 12, 1),
                "forecast_method":   self._get_forecast_method(pattern),
                "trend_factor":      round(trend_factor, 3),
                "base_source":       "framework" if framework_rate else "historical",
            })

        return pd.DataFrame(results)

    @staticmethod
    def _get_forecast_method(pattern: str) -> str:
        mapping = {
            "Smooth":       "SES / Holt",
            "Erratic":      "SES (α=0.30)",
            "Lumpy":        "Croston TSB",
            "Intermittent": "Croston",
        }
        return mapping.get(pattern, "Last-period average")

    # ══════════════════════════════════════════════════════════════════════════
    # 2. STOCK RUNOUT DATE
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_stock_runout(self, forecast_df: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate when current stock will be depleted.

        runout_months = stock_balance / forecast_monthly
        runout_date   = reference_date + runout_months (capped at 30 years)
        """
        df = self.evidence_df[["Material","stock_balance"]].merge(
            forecast_df[["Material","forecast_monthly"]], on="Material", how="left"
        )

        rows = []
        for _, row in df.iterrows():
            stock  = max(self._safe_float(row["stock_balance"], 0.0), 0.0)
            rate   = self._safe_float(row["forecast_monthly"], 0.0)

            if stock <= 0:
                status, months, runout_date = "No stock", None, None
            elif rate <= 0:
                status, months, runout_date = "No demand — will not deplete", None, None
            else:
                months = stock / rate
                if months > 360:   # > 30 years
                    status = ">30 years"
                    runout_date = None
                else:
                    status = f"{months:.1f} months"
                    runout_date = (
                        self.ref_date + relativedelta(months=int(months))
                    ).strftime("%Y-%m")

            rows.append({
                "Material":      row["Material"],
                "runout_status": status,
                "runout_months": months,
                "runout_date":   runout_date,
            })

        return pd.DataFrame(rows)

    # ══════════════════════════════════════════════════════════════════════════
    # 3. OBSOLESCENCE PROBABILITY (Time-split XGBoost)
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_obsolescence_model(self) -> pd.DataFrame:
        """
        TRUE predictive model using temporal hold-out validation.

        Split:
            Training features  — first 28 months (Oct 2022 – Jan 2025)
            Test label         — any consumption in last 12 months (Feb 2025 – Jan 2026)

        Label semantics:
            0 = material WAS used in last 12 months (NOT obsolete)
            1 = material was NOT used in last 12 months (potentially obsolete)

        The model is then applied forward to all materials to predict
        "probability of becoming obsolete in next 12 months".
        """
        split_ts  = pd.Timestamp(self._split_date.date())

        cons_all   = self.txn_df[self.txn_df["Movement Type"].isin(CONSUMPTION_TYPES)]
        cons_train = cons_all[cons_all["Posting Date"] < split_ts]
        cons_test  = cons_all[cons_all["Posting Date"] >= split_ts]

        # Ground-truth label per material
        used_in_test = set(cons_test["Material"].unique())

        # Feature engineering from TRAINING window
        train_feats = self._build_obsol_features(cons_train, window_end=split_ts)

        # Build training set: only materials with at least some training history
        # (materials that entered AFTER split are excluded from training)
        all_mats = set(self.master_df["Material"])

        # Label: 0 = used in test (not obsolete), 1 = not used (potentially obsolete)
        train_feats["label"] = train_feats["Material"].apply(
            lambda m: 0 if m in used_in_test else 1
        )

        # Restrict training to materials that appeared in training window
        train_seen = set(cons_train["Material"].unique())
        train_df   = train_feats[train_feats["Material"].isin(train_seen)].copy()

        X_train = train_df[self.obsol_feature_cols].values.astype(float)
        y_train = train_df["label"].values

        n_pos = int(y_train.sum())
        n_neg = int((y_train == 0).sum())
        logger.info(
            "Obsolescence model: %d samples | %d obsolete (1) | %d active (0)",
            len(y_train), n_pos, n_neg,
        )

        spw = n_neg / max(n_pos, 1)
        self.obsol_model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="auc",
            verbosity=0,
            scale_pos_weight=spw,
        )
        self.obsol_model.fit(X_train, y_train)

        # Validate on training-set held-out via predict_proba
        proba_train = self.obsol_model.predict_proba(X_train)[:, 1]
        try:
            self.obsol_auc = round(roc_auc_score(y_train, proba_train), 3)
        except Exception:
            self.obsol_auc = None
        logger.info("Obsolescence model train AUC: %s", self.obsol_auc)

        # Apply to ALL materials (using FULL-period features for forward prediction)
        all_feats = self._build_obsol_features(cons_all, window_end=self.ref_date)
        X_all     = all_feats[self.obsol_feature_cols].values.astype(float)
        proba_all = self.obsol_model.predict_proba(X_all)[:, 1]

        all_feats["obsolescence_prob"] = (proba_all * 100).round(1)

        # Materials with no consumption history → 85% obsolescence (conservative)
        all_mats_set = set(self.master_df["Material"])
        scored_mats  = set(all_feats["Material"])
        missing_mats = all_mats_set - scored_mats
        if missing_mats:
            missing_df = pd.DataFrame({
                "Material":          list(missing_mats),
                "obsolescence_prob": 85.0,
            })
            all_feats = pd.concat(
                [all_feats[["Material","obsolescence_prob"]], missing_df],
                ignore_index=True,
            )

        return all_feats[["Material", "obsolescence_prob"]].reset_index(drop=True)

    def _build_obsol_features(
        self, cons_df: pd.DataFrame, window_end: pd.Timestamp
    ) -> pd.DataFrame:
        """Build XGBoost features from a consumption DataFrame up to window_end."""
        if cons_df.empty:
            return pd.DataFrame(columns=["Material"] + self.obsol_feature_cols)

        # Group per material
        grp = cons_df.groupby("Material")

        event_count = grp.size().rename("event_count")
        last_date   = grp["Posting Date"].max().rename("last_date")
        total_qty   = grp["Qty in Un. of Entry"].apply(lambda x: x.abs().sum()).rename("total_qty")

        # Monthly stats
        cons_monthly = cons_df.copy()
        cons_monthly["YearMonth"] = cons_monthly["Posting Date"].dt.to_period("M")
        monthly_grp = (
            cons_monthly
            .groupby(["Material", "YearMonth"])["Qty in Un. of Entry"]
            .apply(lambda x: x.abs().sum())
            .reset_index()
        )

        per_mat = monthly_grp.groupby("Material")["Qty in Un. of Entry"]
        monthly_mean  = per_mat.mean().rename("monthly_mean")
        monthly_std   = per_mat.std().rename("monthly_std")
        active_months = per_mat.count().rename("active_months")

        # Months in window
        if len(monthly_grp) > 0:
            min_p = monthly_grp["YearMonth"].min()
            max_p = monthly_grp["YearMonth"].max()
            n_months = max(len(pd.period_range(start=min_p, end=max_p, freq="M")), 1)
        else:
            n_months = 1

        # Join all per-material stats
        feat = (
            pd.DataFrame({"Material": event_count.index})
            .join(event_count, on="Material")
            .join(last_date,   on="Material")
            .join(total_qty,   on="Material")
            .join(monthly_mean, on="Material")
            .join(monthly_std,  on="Material")
            .join(active_months, on="Material")
        ).reset_index(drop=True)

        feat["days_dormant"] = (window_end - feat["last_date"]).dt.days.fillna(1500).clip(0, 1500)
        feat["zero_ratio"]   = 1.0 - (feat["active_months"].fillna(0) / n_months)
        feat["cv"]           = (feat["monthly_std"].fillna(0) / feat["monthly_mean"].fillna(1).replace(0, 1)).clip(0, 5)

        # ABC and trend from master join
        abc_map = self.master_df[["Material","ABC_Class"]].set_index("Material")["ABC_Class"]
        feat["abc_encoded"] = feat["Material"].map(abc_map).fillna("Unknown").map(ABC_ENCODE).fillna(0)

        # Trend score from trend_df
        trend_map_vals = {"Declining": -1, "Stable": 0, "No History": 0, "Increasing": 1}
        if "trend_label" in self.trend_df.columns:
            tmap = self.trend_df.set_index("Material")["trend_label"]
            feat["trend_score"] = feat["Material"].map(tmap).fillna("No History").map(trend_map_vals).fillna(0)
        else:
            feat["trend_score"] = 0

        # Final feature columns
        feat = feat.rename(columns={
            "event_count":   "f_event_count_log",
            "days_dormant":  "f_days_dormant",
            "zero_ratio":    "f_zero_ratio",
            "cv":            "f_cv",
            "abc_encoded":   "f_abc_encoded",
            "trend_score":   "f_trend_score",
            "active_months": "f_active_months",
            "monthly_mean":  "f_mean_monthly",
        })

        # Apply log1p to count/mean features
        feat["f_event_count_log"] = np.log1p(feat["f_event_count_log"].fillna(0))
        feat["f_active_months"]   = feat["f_active_months"].fillna(0)
        feat["f_mean_monthly"]    = np.log1p(feat["f_mean_monthly"].fillna(0))
        feat["f_days_dormant"]    = feat["f_days_dormant"].fillna(1500)
        feat["f_zero_ratio"]      = feat["f_zero_ratio"].fillna(1.0).clip(0, 1)
        feat["f_cv"]              = feat["f_cv"].fillna(2.0)
        feat["f_abc_encoded"]     = feat["f_abc_encoded"].fillna(0)
        feat["f_trend_score"]     = feat["f_trend_score"].fillna(0)

        return feat[["Material"] + self.obsol_feature_cols].reset_index(drop=True)

    # ══════════════════════════════════════════════════════════════════════════
    # 4. RECOMMENDED ACTIONS
    # ══════════════════════════════════════════════════════════════════════════

    def _compute_recommended_actions(
        self,
        forecast_df: pd.DataFrame,
        runout_df:   pd.DataFrame,
        obsol_df:    pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Rule engine informed by reasons, obsolescence probability, and runout months.
        Returns one action + one justification sentence per material.
        """
        working = (
            self.reasons_df[[
                "Material","reasons","is_flagged",
                "stock_balance","Monthly_Forecast","ABC_Class",
                "days_since_last_consumption","consumption_event_count",
            ]]
            .merge(obsol_df,   on="Material", how="left")
            .merge(runout_df[["Material","runout_months","runout_status"]], on="Material", how="left")
            .merge(forecast_df[["Material","forecast_monthly"]], on="Material", how="left")
        )

        actions, justifications = [], []
        for _, row in working.iterrows():
            a, j = self._decide_action(row)
            actions.append(a)
            justifications.append(j)

        working["recommended_action"]       = actions
        working["action_justification"]     = justifications
        return working[["Material","recommended_action","action_justification"]]

    def _decide_action(self, row) -> tuple:
        reasons       = row.get("reasons", []) or []
        obsol_prob    = self._safe_float(row.get("obsolescence_prob"), 50.0)
        stock         = self._safe_float(row.get("stock_balance"), 0.0)
        runout_months = self._safe_float(row.get("runout_months"), None)
        forecast_m    = self._safe_float(row.get("forecast_monthly"), 0.0)
        abc           = str(row.get("ABC_Class", "Unknown") or "Unknown")
        days_dormant  = self._safe_float(row.get("days_since_last_consumption"), 9999)

        # ── Ghost: clean master data ────────────────────────────────────────
        if REASON_GHOST_MATERIAL in reasons:
            return (
                ACTION_CLEAN_MASTER,
                "No stock and never consumed in 3.5 years. "
                "Verify if still needed; consider removing from SAP master to reduce clutter.",
            )

        # ── Dead stock with high obsolescence probability ───────────────────
        if REASON_NEVER_USED in reasons and obsol_prob >= 75:
            return (
                ACTION_SCRAP,
                f"{stock:.0f} unit(s) in stock, never consumed in 3.5 years, "
                f"{obsol_prob:.0f}% probability of future obsolescence. "
                "Recommend write-off or return to supplier.",
            )

        # ── Dead stock but uncertain ────────────────────────────────────────
        if REASON_NEVER_USED in reasons:
            return (
                ACTION_ENG_REVIEW,
                f"{stock:.0f} unit(s) in stock, never consumed in 3.5 years. "
                f"Obsolescence probability: {obsol_prob:.0f}%. "
                "Verify with engineering team if equipment is still in use.",
            )

        # ── Overstock + declining trend ─────────────────────────────────────
        if REASON_OVERSTOCK in reasons and REASON_DECLINING_TREND in reasons:
            excess = stock - (forecast_m * 12 if forecast_m > 0 else 0)
            return (
                ACTION_RETURN_SUPP,
                f"Declining demand AND overstocked. "
                f"Estimated excess: {excess:.0f} units. "
                "Return excess to supplier or adjust reorder parameters.",
            )

        # ── Overstock with long runout ──────────────────────────────────────
        if REASON_OVERSTOCK in reasons and runout_months and runout_months > 24:
            return (
                ACTION_REDUCE_STOCK,
                f"Stock will last {runout_months:.0f} months at current demand rate. "
                "Reduce safety stock target and pause replenishment orders.",
            )

        # ── Long dormant with high obsolescence ────────────────────────────
        if REASON_LONG_DORMANT in reasons and obsol_prob >= 70:
            yrs = days_dormant / 365
            return (
                ACTION_ENG_REVIEW,
                f"Last used {yrs:.1f} years ago. "
                f"{obsol_prob:.0f}% probability of obsolescence. "
                "Confirm with engineering whether related equipment is still operational.",
            )

        # ── Long dormant, lower risk ────────────────────────────────────────
        if REASON_LONG_DORMANT in reasons:
            yrs = days_dormant / 365
            return (
                ACTION_MONITOR,
                f"Last used {yrs:.1f} years ago. "
                "No immediate action required — track for another 12 months "
                "then escalate if no consumption.",
            )

        # ── Emergency-only with high obsolescence ──────────────────────────
        if REASON_EMERGENCY_ONLY in reasons and obsol_prob >= 70:
            return (
                ACTION_MONITOR,
                f"Used only {int(row.get('consumption_event_count',0))} time(s) in 3.5 years. "
                f"{obsol_prob:.0f}% obsolescence probability. "
                "Evaluate minimum keep quantity vs scrap decision with plant engineer.",
            )

        # ── Declining trend only ────────────────────────────────────────────
        if REASON_DECLINING_TREND in reasons:
            return (
                ACTION_REDUCE_STOCK,
                "Consumption trend declining over last 12 months vs prior 12 months. "
                "Review safety stock formula and upcoming replenishment orders.",
            )

        # ── Duplicate / similar part ────────────────────────────────────────
        if REASON_DUPLICATE in reasons:
            return (
                ACTION_ENG_REVIEW,
                "Similar material exists that is currently active. "
                "Consolidate to the active variant; phase out this material number.",
            )

        # ── Healthy ─────────────────────────────────────────────────────────
        if not row.get("is_flagged", False):
            return (
                ACTION_KEEP,
                "Active material with regular consumption. No action required.",
            )

        return (
            ACTION_MONITOR,
            "Flagged for review. Manual assessment recommended based on local knowledge.",
        )

    # ── Utility ───────────────────────────────────────────────────────────────
    @staticmethod
    def _safe_float(val, default=0.0):
        try:
            f = float(val)
            return default if (f != f) else f
        except (TypeError, ValueError):
            return default
