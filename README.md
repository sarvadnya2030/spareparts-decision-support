# Spare Parts XAI — Inventory Decision-Support System

A production-grade analytics engine that analyses **50,119 spare parts** across **208,072 transactions** (FY23–FY26) to identify dead stock, duplicates, and obsolete inventory — with fully explainable, rule-based reasoning for every flagged material.

**Repo:** https://github.com/sarvadnya2030/spareparts-decision-support
**Live demo:** *(deploy via [share.streamlit.io](https://share.streamlit.io) — see instructions below)*

---

## What Problem Does It Solve?

Manufacturing warehouses accumulate spare parts that:
- Were ordered once and never used (dead stock)
- Have the same description registered multiple times under different SAP IDs (duplicates)
- Were used historically but consumption stopped >2 years ago (dormant)
- Are stocked far beyond any realistic forecast demand (overstock)

This tool reads raw SAP transaction exports and surfaces **actionable, explainable decisions** — not black-box ML probabilities.

---

## Dataset

| File | Size | Contents |
|---|---|---|
| `data/Spareparts warehouse (data FY23+FY24+FY25+FY26).xlsx` | 22 MB | 208,072 SAP movement transactions (Oct 2022 – Feb 2026) + 50,119 material master records |
| `data/Spareparts_Demand_Forecast_Framework.xlsx` | 1.9 MB | 27,784 material forecasts with ABC/XYZ classification, monthly demand, safety stock |

**SAP movement types used:**
- Consumption (demand signal): `201, 261, 551, 711`
- Receipts / replenishment: `101, 921`
- Reversals: `202, 262, 552, 712`

---

## Pipeline — 6 Sequential Engines

```
Raw Excel files
      │
      ▼
┌─────────────────┐
│  1. DataLoader  │  Loads both files, merges on Material ID, validates types
└────────┬────────┘
         │
         ▼
┌──────────────────────┐
│  2. EvidenceExtractor│  Per-material: days dormant, stock balance,
└────────┬─────────────┘  consumption event count, storage age category
         │
         ▼
┌──────────────────┐
│  3. TrendAnalyzer│  Compares last-12-months vs prior-12-months qty
└────────┬─────────┘  → Increasing / Stable / Declining / No History
         │
         ▼
┌────────────────────┐
│  4. DuplicateDetector│  Embeds descriptions → FAISS ANN search → Union-Find
└────────┬─────────────┘  family clusters (see Embedding section below)
         │
         ▼
┌──────────────────┐
│  5. ReasoningEngine│  7 transparent rule engines → reason codes per material
└────────┬──────────┘
         │
         ▼
┌──────────────────────┐
│  5b. RiskScorer      │  Weighted formula: dormancy(35) + stock(20)
└────────┬─────────────┘  + reasons(30) + ABC(10) + CV(5) → 0–100 score
         │
         ▼
┌──────────────────────┐
│  6. PredictionEngine │  Demand forecast · stock runout date
└────────┬─────────────┘  · XGBoost obsolescence model · recommended action
         │
         ▼
  50,119 materials with
  Risk Tier + Confidence Score
  + Reason Codes + Action
```

---

## 7 Reason Codes

Every flagged material receives one or more of these explainable codes:

| Code | Label | Condition |
|---|---|---|
| `REASON_NEVER_USED` | Dead Stock (Never Used) | Consumption = 0 AND stock balance > 0 |
| `REASON_GHOST_MATERIAL` | Ghost in SAP Master | Consumption = 0 AND stock balance = 0 |
| `REASON_LONG_DORMANT` | Long Dormant (>2yr) | Last consumption > 730 days ago |
| `REASON_DECLINING_TREND` | Declining Trend | Last 12m qty < prior 12m qty × 0.50 |
| `REASON_DUPLICATE` | Duplicate / Similar Part | Cosine similarity ≥ 0.75 with another material |
| `REASON_OVERSTOCK` | Overstock vs Forecast | Stock balance > monthly forecast × 24 months |
| `REASON_EMERGENCY_ONLY` | Emergency-Only Usage | ≤ 2 consumption events AND last use > 1 year ago |

---

## Key Results (FY23–FY26 dataset)

| Metric | Value |
|---|---|
| Total materials analysed | 50,119 |
| Transactions processed | 208,072 |
| Materials flagged (≥1 reason) | 34,793 (69.4%) |
| Never consumed (dead stock + ghost) | **22,336 (44.6%)** |
| — of which have positive stock balance | 7,411 (need write-off) |
| — of which have zero stock (SAP phantoms) | 14,925 (need SAP cleanup) |
| Long dormant (>2yr silent) | 4,469 |
| Duplicate / similar part families | 2,360 families across 45,344 materials |
| Exact description duplicates (sim=1.0) | **34,305 (68.4%)** — different SAP IDs, same text |
| High risk | 8,420 |
| Medium risk | 3,808 |
| Recommended for scrap / write-off | 7,411 |

### ABC Class vs Risk Tier

| ABC | High | Medium | Low | None |
|---|---|---|---|---|
| A (critical) | 4 | 45 | 139 | 607 |
| B | 54 | 367 | 780 | 3,430 |
| C | 951 | 3,396 | 2,353 | 15,657 |
| Unknown | 7,411 | 0 | 14,925 | 0 |

A items are almost entirely safe — as expected for actively consumed critical parts.
Unknown-High = exactly the REASON_NEVER_USED count (materials with stock but no SAP forecast).

---

## Embedding Model — `all-MiniLM-L6-v2`

**Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, ~90 MB, auto-downloaded from HuggingFace)

### Why this model was chosen over `bge-m3`

| | bge-m3 (old) | all-MiniLM-L6-v2 (current) |
|---|---|---|
| First-run time | 15–20 minutes | ~3 minutes |
| Cache size | 196 MB | 74 MB |
| Requires Ollama | Yes | No |
| Dim | 1024 | 384 |

### What it actually does for Dutch descriptions

**Important caveat:** `all-MiniLM-L6-v2` was trained primarily on English. It does **not** understand Dutch semantics.

| Pair | Similarity | Model behaviour |
|---|---|---|
| `LAGER` ↔ `BEARING` (same part, Dutch/English) | 0.097 | Not recognised as equivalent |
| `KABELBINDER` ↔ `CABLE TIE` | 0.142 | Not recognised as equivalent |
| `KUPPLUNG` ↔ `KUPPLUNG` | 1.000 | Identical string — correct |
| `BLEGEE INSATZ` ↔ `BLEGEEINSATZ` | 0.915 | Typo/spacing variant — correct |
| `FANGSTEMPEL` ↔ `FANGSTEMPELHALTER` | 0.892 | Shares prefix — borderline |

**What the model reliably catches:**
- Exact description duplicates (sim = 1.0) → 34,305 materials — 100% valid
- Typo and word-boundary variants (`BLEGEE INSATZ` / `BLEGEEINSATZ`)
- Reordered tokens (`BEARING SKF 6205` / `BEARING 6205 SKF`)

**What it misses:**
- Cross-language duplicates (`LAGER` / `BEARING`)
- True Dutch synonyms (`BOUT` / `SCHROEF`)

**Large cluster caveat:** Union-Find transitivity can create large "category clusters" (e.g., all materials with "INSERT" in the description) through bridging materials. Families with >50 members should be treated as "SAP category clusters" rather than confirmed exact duplicates.

---

## Risk Scoring Formula

```
score = dormancy_score(35) + stock_score(20) + reason_score(30) + abc_score(10) + cv_score(5)
```

| Component | Max pts | Logic |
|---|---|---|
| Dormancy | 35 | Linear scale from last consumption date to 3+ years |
| Stock | 20 | Binary: has positive stock balance |
| Reasons | 30 | Weighted sum of active reason codes |
| ABC class | 10 | C=8, B=5, A=2, Unknown=4 |
| CV | 5 | High demand variability reduces score |

Tiers: **High** ≥ 0.80 · **Medium** ≥ 0.60 · **Low** ≥ 0.40 · **None** < 0.40

---

## Dashboard Pages

| Page | Description |
|---|---|
| Home / Run Analysis | Execute full pipeline with live progress bar |
| Summary Dashboard | Risk tier distribution, reason code heatmaps, trend breakdown |
| Flagged Materials | Searchable/filterable table of all 34,793 flagged materials |
| Material Detail | Deep dive: time series, reason explanation, similar parts |
| Part Family Browser | Semantic clusters — browse duplicate families |
| Predictions | Demand forecast charts, stock runout dates, XGBoost obsolescence |
| Export | Download results as Excel / CSV |

---

## Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/sarvadnya2030/spareparts-decision-support.git
cd spareparts-decision-support

# 2. Install dependencies  (Python 3.10+)
pip install -r requirements.txt

# 3. Launch
streamlit run app.py --server.port 8503
```

Open **http://localhost:8503** → click **Run Analysis**.

**First run:** ~3–4 minutes (downloads `all-MiniLM-L6-v2` from HuggingFace, embeds 50K descriptions).
**Subsequent runs:** < 1 second for embeddings (cache at `.cache/`).

---

## Deploying on Streamlit Community Cloud

1. Fork / push this repo to your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, main file `app.py`.
4. Click **Deploy**.

No secrets or environment variables required — the app is fully self-contained.

> **Note on cold-start time:** Streamlit Cloud's free tier will download the `all-MiniLM-L6-v2` model (~90 MB) and embed 50K descriptions on the first run after a cold restart (~4–6 minutes). Subsequent sessions reuse the in-memory cache for the duration of the deployment.

---

## Configuration

All thresholds are in `utils/constants.py`. Change them without touching engine code:

```python
DORMANT_DAYS      = 730    # days without consumption → LONG_DORMANT
OVERSTOCK_MONTHS  = 24     # stock > forecast × N → OVERSTOCK
SIM_THRESHOLD     = 0.75   # cosine similarity for family grouping
EMBED_MODEL       = "all-MiniLM-L6-v2"
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit 1.40+ |
| Data | Pandas, NumPy, OpenPyXL |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector search | FAISS (CPU) |
| ML | XGBoost (obsolescence probability) |
| Charts | Plotly |

---

## Caveats & Honest Limitations

1. **Dutch language**: The embedding model does not understand Dutch. Duplicate detection works on token/subword overlap, not semantic meaning. Cross-language duplicates (`LAGER`/`BEARING`) are not detected.
2. **Large families**: Families with >50 members are often Union-Find artefacts (category clusters, not true duplicates). Review before acting.
3. **No automated deletions**: This is a decision-intelligence tool. Every recommendation requires human review before action in SAP.
4. **Forecast coverage**: 22,336 materials (44.6%) have no SAP forecast. Their ABC class shows as "Unknown" and scores are based on transaction evidence alone.
