"""
Tool 1 — Spare Parts XAI: All shared constants, thresholds, paths, and colour maps.
Every other module imports from here. Change thresholds here only.
"""
from pathlib import Path

# ── Root & data paths (relative — works locally and on Streamlit Cloud) ────────
_ROOT          = Path(__file__).resolve().parent.parent   # = tool1/
DATA_DIR       = _ROOT / "data"
WAREHOUSE_FILE = DATA_DIR / "Spareparts warehouse (data FY23+FY24+FY25+FY26).xlsx"
FORECAST_FILE  = DATA_DIR / "Spareparts_Demand_Forecast_Framework.xlsx"

# ── Movement type sets ─────────────────────────────────────────────────────────
# Consumption = demand signal (outflows)
CONSUMPTION_TYPES = {201, 261, 551, 711}
# Receipts / stock corrections (inflows)
RECEIPT_TYPES     = {101, 921}
# Reversals (net out corrections — treated as reducing qty already recorded)
REVERSAL_TYPES    = {202, 262, 552, 712}

# ── Evidence / reasoning thresholds ───────────────────────────────────────────
DORMANT_DAYS          = 730    # > 2 years without consumption → LONG_DORMANT
OVERSTOCK_MONTHS      = 24     # stock > monthly_forecast × 24 → OVERSTOCK
EMERGENCY_MAX_EVENTS  = 2      # ≤ 2 consumption events → EMERGENCY_ONLY candidate
EMERGENCY_MIN_DAYS    = 365    # no consumption in > 1 year → EMERGENCY_ONLY (tightened from 180)

# Trend comparison: period-over-period (last 12m vs prior 12m)
TREND_DECLINE_RATIO   = 0.50   # last 12m < prev 12m * 0.50 → Declining (≥50% drop)
TREND_INCREASE_RATIO  = 1.50   # last 12m > prev 12m * 1.50 → Increasing (≥50% rise)
TREND_MIN_PREV_QTY    = 2.0    # prev 12m must have at least this quantity to classify

# ── Duplicate / family detection ───────────────────────────────────────────────
EMBED_MODEL   = "all-MiniLM-L6-v2"   # sentence-transformers model (local cache)
EMBED_DIM     = 384
FAISS_TOP_K   = 10               # neighbours to retrieve per material
SIM_THRESHOLD = 0.75             # cosine similarity for same-family grouping
CACHE_DIR     = _ROOT / ".cache"
EMBED_CACHE   = CACHE_DIR / "descriptions_embeddings.npy"
MATID_CACHE   = CACHE_DIR / "descriptions_material_ids.pkl"

# Batch size for SentenceTransformer encoding
EMBED_BATCH_SIZE = 512

# ── Trend analysis ─────────────────────────────────────────────────────────────
MIN_MONTHS_FOR_TREND  = 6     # fewer non-zero months → 'No History'
TREND_SLOPE_THRESHOLD = 0.05  # |slope / mean| > this → Increasing or Declining
TREND_P_THRESHOLD     = 0.10  # p-value significance

# ── Risk scoring thresholds ────────────────────────────────────────────────────
HIGH_RISK_THRESHOLD   = 0.80
MEDIUM_RISK_THRESHOLD = 0.60
LOW_RISK_THRESHOLD    = 0.40

# ── ABC class encoding for ML features ────────────────────────────────────────
ABC_ENCODE = {"A": 3, "B": 2, "C": 1, "Unknown": 0}

# ── Storage age bins ───────────────────────────────────────────────────────────
STORAGE_AGE_BINS   = [0, 365, 730, 1095, float("inf")]
STORAGE_AGE_LABELS = ["0-1yr", "1-2yr", "2-3yr", "3+yr"]

# ── Reason codes ───────────────────────────────────────────────────────────────
REASON_NEVER_USED      = "REASON_NEVER_USED"
REASON_GHOST_MATERIAL  = "REASON_GHOST_MATERIAL"   # in SAP master, zero stock, never consumed
REASON_LONG_DORMANT    = "REASON_LONG_DORMANT"
REASON_DECLINING_TREND = "REASON_DECLINING_TREND"
REASON_DUPLICATE       = "REASON_DUPLICATE"
REASON_OVERSTOCK       = "REASON_OVERSTOCK"
REASON_EMERGENCY_ONLY  = "REASON_EMERGENCY_ONLY"

REASON_LABELS = {
    REASON_NEVER_USED:      "Dead Stock (Never Used)",
    REASON_GHOST_MATERIAL:  "Ghost in SAP Master",
    REASON_LONG_DORMANT:    "Long Dormant (>2yr)",
    REASON_DECLINING_TREND: "Declining Trend",
    REASON_DUPLICATE:       "Duplicate / Similar Part",
    REASON_OVERSTOCK:       "Overstock vs Forecast",
    REASON_EMERGENCY_ONLY:  "Emergency-Only Usage",
}

# Confidence scoring weights (sum ≤ 100)
CONFIDENCE_WEIGHTS = {
    "dormancy":     35,   # how long since last use (max 35 pts)
    "stock":        20,   # has positive stock (binary boost)
    "reasons":      30,   # weighted reason codes (max 30 pts)
    "abc":          10,   # A/B/C class urgency
    "cv":            5,   # demand variability
}

REASON_CONF_WEIGHTS = {
    REASON_NEVER_USED:       25,
    REASON_LONG_DORMANT:     18,
    REASON_OVERSTOCK:        14,
    REASON_DECLINING_TREND:  12,
    REASON_DUPLICATE:         8,
    REASON_EMERGENCY_ONLY:    5,
    REASON_GHOST_MATERIAL:    3,
}

ALL_REASONS = list(REASON_LABELS.keys())

# ── Colour palette ─────────────────────────────────────────────────────────────
RISK_COLORS = {
    "High":   "#d62728",
    "Medium": "#ff7f0e",
    "Low":    "#2ca02c",
    "None":   "#aec7e8",
}

ABC_COLORS = {
    "A": "#d62728",
    "B": "#ff7f0e",
    "C": "#1f77b4",
    "Unknown": "#aec7e8",
}

TREND_COLORS = {
    "Increasing": "#2ca02c",
    "Stable":     "#1f77b4",
    "Declining":  "#d62728",
    "No History": "#aec7e8",
}
