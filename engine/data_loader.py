"""
Tool 1 — Data Loader
Loads both xlsx source files, validates, and merges into:
  master_df  — 50,119 rows, one per material (with forecast columns where available)
  txn_df     — 208,118 transaction rows
"""
import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from utils.constants import (
    WAREHOUSE_FILE,
    FORECAST_FILE,
    CONSUMPTION_TYPES,
    RECEIPT_TYPES,
)

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Loads, validates, and merges both SAP xlsx data sources.

    Usage:
        loader = DataLoader()
        master_df, txn_df = loader.load(progress_callback=cb)
        warnings = loader.validate()
    """

    def __init__(
        self,
        warehouse_path: Optional[Path] = None,
        forecast_path: Optional[Path] = None,
    ):
        self.warehouse_path = Path(warehouse_path) if warehouse_path else WAREHOUSE_FILE
        self.forecast_path  = Path(forecast_path)  if forecast_path  else FORECAST_FILE

        self._materials_df: Optional[pd.DataFrame] = None
        self._txn_df:       Optional[pd.DataFrame] = None
        self._forecast_df:  Optional[pd.DataFrame] = None
        self.master_df:     Optional[pd.DataFrame] = None
        self.txn_df:        Optional[pd.DataFrame] = None

    # ── Public entry point ────────────────────────────────────────────────────

    def load(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Full pipeline: load → merge → return (master_df, txn_df).

        Args:
            progress_callback: callable(fraction 0-1, message str) for UI updates.

        Returns:
            (master_df, txn_df)
        """
        def _cb(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(frac, msg)
            logger.info("[%.0f%%] %s", frac * 100, msg)

        _cb(0.00, "Loading materials master list…")
        self._materials_df = self._load_materials_master()

        _cb(0.15, "Loading transaction data (208 K rows, please wait)…")
        self._txn_df = self._load_transactions()

        _cb(0.70, "Loading demand forecast framework…")
        self._forecast_df = self._load_forecast_framework()

        _cb(0.90, "Merging data sources…")
        self.master_df = self._merge_all()
        self.txn_df    = self._txn_df

        _cb(1.00, "Data loaded successfully.")
        logger.info(
            "master_df: %d rows | txn_df: %d rows",
            len(self.master_df),
            len(self.txn_df),
        )
        return self.master_df, self.txn_df

    # ── Individual loaders ────────────────────────────────────────────────────

    def _load_materials_master(self) -> pd.DataFrame:
        """
        Reads 'Materials' sheet from warehouse xlsx.
        Returns: DataFrame columns=[Material, Description]
        """
        df = pd.read_excel(
            self.warehouse_path,
            sheet_name="Materials",
            dtype={"Material": str, "Material Description": str},
        )
        df = df.rename(columns={"Material Description": "Description"})
        df["Material"]    = df["Material"].str.strip()
        df["Description"] = df["Description"].fillna("").str.strip()
        df = df.drop_duplicates(subset="Material")
        logger.info("Materials master: %d rows", len(df))
        return df

    def _load_transactions(self) -> pd.DataFrame:
        """
        Reads DATA sheet from warehouse xlsx.
        Keeps 8 key columns, casts dtypes, drops invalid rows.
        """
        df = pd.read_excel(
            self.warehouse_path,
            sheet_name="DATA FY23 till FY26FM04 (incl.)",
            dtype={"Material": str},
            parse_dates=["Posting Date"],
        )

        # Keep only columns we need
        keep = [
            "Material",
            "Material Document",
            "Movement Type",
            "Posting Date",
            "Qty in Un. of Entry",
            "Unit of Entry",
            "Cost Center",
            "Order",
        ]
        df = df[[c for c in keep if c in df.columns]].copy()

        # Clean types
        df["Material"] = df["Material"].astype(str).str.strip()

        # Movement Type: stored as int64 in file
        df["Movement Type"] = pd.to_numeric(df["Movement Type"], errors="coerce")
        df = df.dropna(subset=["Movement Type"])
        df["Movement Type"] = df["Movement Type"].astype(int)

        # Quantity
        df["Qty in Un. of Entry"] = pd.to_numeric(
            df["Qty in Un. of Entry"], errors="coerce"
        )
        df = df.dropna(subset=["Qty in Un. of Entry", "Material", "Posting Date"])

        # Reject obviously wrong dates
        df = df[df["Posting Date"] >= pd.Timestamp("2020-01-01")]

        logger.info(
            "Transactions: %d rows | %d unique materials | %s to %s",
            len(df),
            df["Material"].nunique(),
            df["Posting Date"].min().date(),
            df["Posting Date"].max().date(),
        )
        return df.reset_index(drop=True)

    def _load_forecast_framework(self) -> pd.DataFrame:
        """
        Reads 'Material Forecasts' sheet from forecast xlsx.
        Row 0 = title (skip), row 1 = headers.
        """
        df = pd.read_excel(
            self.forecast_path,
            sheet_name="Material Forecasts",
            header=1,          # row index 1 is the actual header
            dtype={"Material": str},
        )

        # Rename columns to snake_case
        rename_map = {
            "Material":              "Material",
            "Description":           "Fcst_Description",
            "ABC\nClass":            "ABC_Class",
            "Demand\nPattern":       "Demand_Pattern",
            "Forecast\nMethod":      "Forecast_Method",
            "Total\nConsumed":       "Total_Consumed",
            "Active\nMonths":        "Active_Months",
            "Zero\nRatio":           "Zero_Ratio",
            "CV":                    "CV",
            "Monthly\nForecast":     "Monthly_Forecast",
            "Safety\nStock (95%)":   "Safety_Stock_95",
            "Reorder\nPoint":        "Reorder_Point",
            "Action\nPriority":      "Action_Priority",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        # Clean Material ID
        df["Material"] = df["Material"].astype(str).str.strip()

        # Zero_Ratio: strip '%' and convert to float 0–1
        if "Zero_Ratio" in df.columns:
            df["Zero_Ratio"] = (
                df["Zero_Ratio"]
                .astype(str)
                .str.replace("%", "", regex=False)
                .str.strip()
            )
            df["Zero_Ratio"] = pd.to_numeric(df["Zero_Ratio"], errors="coerce") / 100.0

        # CV to numeric
        if "CV" in df.columns:
            df["CV"] = pd.to_numeric(df["CV"], errors="coerce")

        # Numeric forecast columns
        for col in ["Total_Consumed", "Active_Months", "Monthly_Forecast",
                    "Safety_Stock_95", "Reorder_Point"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.drop_duplicates(subset="Material")
        df = df.drop(columns=["Fcst_Description"], errors="ignore")

        logger.info("Forecast framework: %d materials", len(df))
        return df

    def _merge_all(self) -> pd.DataFrame:
        """
        LEFT JOIN: materials_master LEFT JOIN forecast_df on Material.
        22,336 materials without forecast data get ABC_Class='Unknown'.

        Also handles orphan transaction materials (in txn but not in master).
        """
        # Primary join
        master = self._materials_df.merge(
            self._forecast_df,
            on="Material",
            how="left",
        )

        # Fill missing categorical columns
        master["ABC_Class"]      = master["ABC_Class"].fillna("Unknown")
        master["Demand_Pattern"] = master.get("Demand_Pattern", pd.Series(dtype=str))
        if "Demand_Pattern" not in master.columns:
            master["Demand_Pattern"] = "Unknown"
        master["Demand_Pattern"] = master["Demand_Pattern"].fillna("Unknown")

        # Add any orphan materials present in transactions but missing from master
        master_ids  = set(master["Material"])
        txn_ids     = set(self._txn_df["Material"])
        orphan_ids  = txn_ids - master_ids
        if orphan_ids:
            logger.warning(
                "%d transaction materials not in master — adding with Description='Unknown'",
                len(orphan_ids),
            )
            orphan_rows = pd.DataFrame({
                "Material":    list(orphan_ids),
                "Description": "Unknown",
                "ABC_Class":   "Unknown",
                "Demand_Pattern": "Unknown",
            })
            master = pd.concat([master, orphan_rows], ignore_index=True)

        logger.info("master_df merged: %d rows", len(master))
        return master.reset_index(drop=True)

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self) -> list:
        """
        Runs data quality checks. Returns list of warning strings.
        Call after load().
        """
        warnings = []
        if self.master_df is None or self.txn_df is None:
            return ["validate() called before load()"]

        # Duplicate material IDs in master
        dup_count = self.master_df["Material"].duplicated().sum()
        if dup_count:
            warnings.append(f"{dup_count} duplicate Material IDs in master.")

        # Transactions with no material match (after merge)
        orphan_txn = set(self.txn_df["Material"]) - set(self.master_df["Material"])
        if orphan_txn:
            warnings.append(
                f"{len(orphan_txn)} transaction materials not in master list."
            )

        # Date range sanity
        min_date = self.txn_df["Posting Date"].min()
        max_date = self.txn_df["Posting Date"].max()
        if min_date < pd.Timestamp("2020-01-01"):
            warnings.append(f"Transactions contain dates before 2020: {min_date.date()}")
        if max_date > pd.Timestamp("2027-01-01"):
            warnings.append(f"Transactions contain future dates: {max_date.date()}")

        # Negative qty on receipt movements (should be positive)
        receipts = self.txn_df[self.txn_df["Movement Type"].isin(RECEIPT_TYPES)]
        neg_receipts = (receipts["Qty in Un. of Entry"] < 0).sum()
        if neg_receipts:
            warnings.append(
                f"{neg_receipts} receipt rows have negative quantity — check data."
            )

        if not warnings:
            logger.info("Data validation: no issues found.")
        else:
            for w in warnings:
                logger.warning("DATA QUALITY: %s", w)

        return warnings
