"""
Tool 1 — Evidence Extractor
Computes per-material factual metrics from raw transaction data.
All metrics are deterministic from the data — no ML involved.
"""
import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from utils.constants import (
    CONSUMPTION_TYPES,
    RECEIPT_TYPES,
    STORAGE_AGE_BINS,
    STORAGE_AGE_LABELS,
)

logger = logging.getLogger(__name__)

# Sentinel value for "no event recorded in dataset"
NO_EVENT_DAYS = 9999


class EvidenceExtractor:
    """
    Computes six factual evidence metrics per material.

    Input:
        master_df  — 50,119-row master material list
        txn_df     — 208,118 transaction rows

    Output evidence_df columns:
        Material, days_since_last_consumption, days_since_last_receipt,
        total_consumed_qty, consumption_event_count, stock_balance,
        storage_age_category, last_consumption_date, last_receipt_date
    """

    def __init__(self, master_df: pd.DataFrame, txn_df: pd.DataFrame):
        self.master_df      = master_df
        self.txn_df         = txn_df
        self.reference_date = txn_df["Posting Date"].max()

        # Pre-compute subsets for speed
        self._cons_df = txn_df[txn_df["Movement Type"].isin(CONSUMPTION_TYPES)].copy()
        self._recv_df = txn_df[txn_df["Movement Type"].isin(RECEIPT_TYPES)].copy()

        logger.info(
            "EvidenceExtractor init | ref_date=%s | cons_rows=%d | recv_rows=%d",
            self.reference_date.date(),
            len(self._cons_df),
            len(self._recv_df),
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def extract_all(
        self, progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> pd.DataFrame:
        """
        Run all sub-extractors and return joined evidence_df (50,119 rows).
        """
        def _cb(f: float, m: str):
            if progress_callback:
                progress_callback(f, m)

        _cb(0.0, "Computing last consumption dates…")
        last_cons = self._compute_last_consumption()

        _cb(0.2, "Computing last receipt dates…")
        last_recv = self._compute_last_receipt()

        _cb(0.4, "Computing consumption totals…")
        cons_totals = self._compute_consumption_totals()

        _cb(0.6, "Computing stock balances…")
        stock = self._compute_stock_balance()

        _cb(0.8, "Joining evidence metrics…")
        evidence = (
            self.master_df[["Material"]]
            .merge(last_cons,   on="Material", how="left")
            .merge(last_recv,   on="Material", how="left")
            .merge(cons_totals, on="Material", how="left")
            .merge(stock,       on="Material", how="left")
        )

        # Fill materials with no transaction history
        evidence["consumption_event_count"] = (
            evidence["consumption_event_count"].fillna(0).astype(int)
        )
        evidence["total_consumed_qty"] = evidence["total_consumed_qty"].fillna(0.0)
        evidence["stock_balance"]      = evidence["stock_balance"].fillna(0.0)

        # Days since last event (NaT → NO_EVENT_DAYS)
        evidence["days_since_last_consumption"] = (
            evidence["days_since_last_consumption"].fillna(NO_EVENT_DAYS)
        )
        evidence["days_since_last_receipt"] = (
            evidence["days_since_last_receipt"].fillna(NO_EVENT_DAYS)
        )

        # Storage age category (uses last receipt as proxy)
        evidence["storage_age_category"] = self._compute_storage_age(
            evidence["days_since_last_receipt"]
        )

        _cb(1.0, "Evidence extraction complete.")
        logger.info("evidence_df: %d rows", len(evidence))
        return evidence.reset_index(drop=True)

    # ── Sub-extractors ────────────────────────────────────────────────────────

    def _compute_last_consumption(self) -> pd.DataFrame:
        """Last consumption date and days since then, per material."""
        grp = (
            self._cons_df
            .groupby("Material")["Posting Date"]
            .max()
            .reset_index()
            .rename(columns={"Posting Date": "last_consumption_date"})
        )
        grp["days_since_last_consumption"] = (
            self.reference_date - grp["last_consumption_date"]
        ).dt.days
        return grp

    def _compute_last_receipt(self) -> pd.DataFrame:
        """Last receipt date and days since then, per material."""
        grp = (
            self._recv_df
            .groupby("Material")["Posting Date"]
            .max()
            .reset_index()
            .rename(columns={"Posting Date": "last_receipt_date"})
        )
        grp["days_since_last_receipt"] = (
            self.reference_date - grp["last_receipt_date"]
        ).dt.days
        return grp

    def _compute_consumption_totals(self) -> pd.DataFrame:
        """Total absolute quantity consumed and event count, per material."""
        grp = (
            self._cons_df
            .groupby("Material")
            .agg(
                total_consumed_qty=("Qty in Un. of Entry", lambda x: x.abs().sum()),
                consumption_event_count=("Qty in Un. of Entry", "count"),
            )
            .reset_index()
        )
        return grp

    def _compute_stock_balance(self) -> pd.DataFrame:
        """
        Net stock balance = sum of ALL movement quantities per material.
        Quantities are already signed correctly in the data:
            outflows (201, 261, …) → negative
            inflows  (101, 921, …) → positive
        Negative balance = more issued than received (pre-FY23 receipts missing).
        """
        grp = (
            self.txn_df
            .groupby("Material")["Qty in Un. of Entry"]
            .sum()
            .reset_index()
            .rename(columns={"Qty in Un. of Entry": "stock_balance"})
        )
        return grp

    @staticmethod
    def _compute_storage_age(days_series: pd.Series) -> pd.Series:
        """
        Categorise days_since_last_receipt into storage age bins.
        Materials with no receipt (days == NO_EVENT_DAYS) → '3+yr'.
        """
        return pd.cut(
            days_series.clip(upper=STORAGE_AGE_BINS[-2] + 1),
            bins=STORAGE_AGE_BINS,
            labels=STORAGE_AGE_LABELS,
            right=False,
        ).astype(str).replace("nan", "3+yr")
