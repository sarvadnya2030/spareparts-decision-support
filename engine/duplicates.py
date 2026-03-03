"""
Tool 1 — Duplicate Detector
Detects similar material descriptions using sentence-transformers (all-MiniLM-L6-v2),
FAISS ANN search, and Union-Find family clustering.

Embeddings are cached to disk — first run ~60s, subsequent runs <1s.
Model is loaded once and reused across the session (lazy singleton).
"""
import logging
import pickle
import re
from pathlib import Path
from typing import Callable, Optional

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from utils.constants import (
    EMBED_MODEL,
    EMBED_DIM,
    FAISS_TOP_K,
    SIM_THRESHOLD,
    CACHE_DIR,
    EMBED_CACHE,
    MATID_CACHE,
    EMBED_BATCH_SIZE,
)

# Module-level singleton — loaded once, reused for every analysis run
_ST_MODEL: Optional[SentenceTransformer] = None


logger = logging.getLogger(__name__)


def _get_st_model() -> SentenceTransformer:
    """Return the shared SentenceTransformer instance, loading it if needed."""
    global _ST_MODEL
    if _ST_MODEL is None:
        logger.info("Loading SentenceTransformer model: %s", EMBED_MODEL)
        _ST_MODEL = SentenceTransformer(EMBED_MODEL)
    return _ST_MODEL


class DuplicateDetector:
    """
    Detects part families using semantic similarity of material descriptions.

    Steps:
        1. Embed all descriptions via sentence-transformers all-MiniLM-L6-v2 (384-dim)
        2. L2-normalise → cosine similarity = inner product
        3. FAISS IndexFlatIP for ANN search
        4. Union-Find connected components → family_id per material

    Output family_df columns:
        Material, family_id, family_size, is_duplicate_flag,
        top_similar_materials, top_similar_scores
    """

    def __init__(
        self,
        master_df: pd.DataFrame,
        sim_threshold: float = SIM_THRESHOLD,
        cache_dir: Optional[Path] = None,
    ):
        self.master_df     = master_df
        self.sim_threshold = sim_threshold
        self.cache_dir     = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.embeddings: Optional[np.ndarray] = None   # shape [N, 1024]
        self.material_ids: Optional[list] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def detect_families(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> pd.DataFrame:
        """
        Full pipeline: embed → FAISS search → Union-Find → family_df.
        """
        def _cb(f: float, m: str):
            if progress_callback:
                progress_callback(f, m)
            logger.info("[%.0f%%] %s", f * 100, m)

        _cb(0.0, "Preparing descriptions for embedding…")
        descriptions, material_ids = self._prepare_descriptions()
        self.material_ids = material_ids

        _cb(0.05, "Loading / computing embeddings (all-MiniLM-L6-v2)…")
        self.embeddings = self._encode_descriptions(
            descriptions, material_ids, progress_callback=_cb
        )

        _cb(0.85, "Building FAISS index and searching neighbours…")
        D, I = self._faiss_search(self.embeddings)

        _cb(0.90, "Running Union-Find to detect families…")
        labels = self._union_find_families(
            len(material_ids), D, I, material_ids
        )

        _cb(0.95, "Building family DataFrame…")
        family_df = self._build_family_df(material_ids, labels, D, I)

        _cb(1.0, "Duplicate detection complete.")
        n_families = family_df[family_df["is_duplicate_flag"]]["family_id"].nunique()
        logger.info(
            "family_df: %d rows | %d multi-member families | %d flagged materials",
            len(family_df),
            n_families,
            family_df["is_duplicate_flag"].sum(),
        )
        return family_df

    # ── Description preparation ───────────────────────────────────────────────

    def _prepare_descriptions(self) -> tuple:
        """
        Returns (descriptions list, material_ids list).
        Empty/very-short descriptions get a unique sentinel to prevent false grouping.
        """
        df = self.master_df[["Material", "Description"]].copy()
        df["Description"] = df["Description"].fillna("").str.strip()

        # Sentinel for descriptions that are too short or purely numeric
        _numeric_re = re.compile(r"^\d+$")

        def _clean(row):
            desc = row["Description"]
            if len(desc) < 5 or _numeric_re.match(desc):
                return f"__NODESC_{row['Material']}__"
            return desc

        df["clean_desc"] = df.apply(_clean, axis=1)

        return df["clean_desc"].tolist(), df["Material"].tolist()

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _encode_descriptions(
        self,
        descriptions: list,
        material_ids: list,
        progress_callback: Optional[Callable] = None,
    ) -> np.ndarray:
        """
        Encode descriptions using sentence-transformers all-MiniLM-L6-v2 (384-dim).
        Caches result to disk; reuses cache if material IDs match and shape is correct.
        First run: ~60s for 50K descriptions.  Cache hit: <1s.
        """
        # Try cache
        if EMBED_CACHE.exists() and MATID_CACHE.exists():
            with open(MATID_CACHE, "rb") as f:
                cached_ids = pickle.load(f)
            if cached_ids == material_ids:
                logger.info("Loading embeddings from cache: %s", EMBED_CACHE)
                embeddings = np.load(str(EMBED_CACHE))
                if embeddings.shape == (len(material_ids), EMBED_DIM):
                    logger.info("Cache hit — %d embeddings loaded.", len(material_ids))
                    return embeddings
                else:
                    logger.warning(
                        "Cache shape mismatch (%s vs expected (%d, %d)) — recomputing.",
                        embeddings.shape, len(material_ids), EMBED_DIM,
                    )

        n = len(descriptions)
        logger.info("Encoding %d descriptions with %s…", n, EMBED_MODEL)

        if progress_callback:
            progress_callback(0.10, f"Encoding {n:,} descriptions with {EMBED_MODEL}…")

        model = _get_st_model()
        embeddings = model.encode(
            descriptions,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype("float32")

        if progress_callback:
            progress_callback(0.80, "Normalising vectors…")

        # L2-normalise for cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.clip(norms, 1e-9, None)

        # Save cache
        np.save(str(EMBED_CACHE), embeddings)
        with open(MATID_CACHE, "wb") as f:
            pickle.dump(material_ids, f)
        logger.info("Embeddings saved to cache: %s", EMBED_CACHE)

        return embeddings

    # ── FAISS search ──────────────────────────────────────────────────────────

    def _faiss_search(
        self, embeddings: np.ndarray
    ) -> tuple:
        """
        Build FAISS IndexFlatIP and search top_k+1 neighbours for each vector.
        Returns (D, I) — distances and indices, each shape [N, top_k+1].
        """
        n, d = embeddings.shape
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)

        # top_k + 1 because the closest match is always the vector itself
        k = FAISS_TOP_K + 1
        D, I = index.search(embeddings, k)
        logger.info("FAISS search complete: %d vectors, top-%d", n, k)
        return D, I

    # ── Union-Find ────────────────────────────────────────────────────────────

    def _union_find_families(
        self,
        n: int,
        D: np.ndarray,
        I: np.ndarray,
        material_ids: list,
    ) -> list:
        """
        Build connected components via Union-Find using edges where
        cosine similarity >= SIM_THRESHOLD (excluding self-matches).

        Returns: list of root labels, length n.
        """
        parent = list(range(n))
        rank   = [0] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]  # path compression
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx == ry:
                return
            if rank[rx] < rank[ry]:
                rx, ry = ry, rx
            parent[ry] = rx
            if rank[rx] == rank[ry]:
                rank[rx] += 1

        n_edges = 0
        for i in range(n):
            for k_idx in range(D.shape[1]):
                j   = int(I[i, k_idx])
                sim = float(D[i, k_idx])
                if j == i or j < 0:
                    continue
                if sim >= self.sim_threshold:
                    union(i, j)
                    n_edges += 1

        labels = [find(i) for i in range(n)]
        logger.info(
            "Union-Find: %d edges above %.2f threshold | %d components",
            n_edges,
            self.sim_threshold,
            len(set(labels)),
        )
        return labels

    # ── Build output DataFrame ────────────────────────────────────────────────

    def _build_family_df(
        self,
        material_ids: list,
        labels: list,
        D: np.ndarray,
        I: np.ndarray,
    ) -> pd.DataFrame:
        """
        Assemble family_df with all output columns.
        """
        n = len(material_ids)
        mat_to_idx = {m: i for i, m in enumerate(material_ids)}

        # Family sizes
        from collections import Counter
        label_counts = Counter(labels)

        rows = []
        for i, (mat, lbl) in enumerate(zip(material_ids, labels)):
            fsize = label_counts[lbl]

            # Top similar materials (excluding self, above threshold)
            top_mats   = []
            top_scores = []
            for k_idx in range(D.shape[1]):
                j   = int(I[i, k_idx])
                sim = float(D[i, k_idx])
                if j == i or j < 0:
                    continue
                if sim >= self.sim_threshold and len(top_mats) < 3:
                    top_mats.append(material_ids[j])
                    top_scores.append(round(sim, 4))

            # family_id: use root index as string label; singletons get None
            family_id = f"FAM_{lbl:06d}" if fsize > 1 else None

            rows.append({
                "Material":              mat,
                "family_id":             family_id,
                "family_size":           fsize if fsize > 1 else 1,
                "is_duplicate_flag":     fsize > 1,
                "top_similar_materials": top_mats,
                "top_similar_scores":    top_scores,
            })

        family_df = pd.DataFrame(rows)

        # Join back to master to include all materials (master may have more than txn)
        all_mats   = pd.DataFrame({"Material": self.master_df["Material"]})
        family_df  = all_mats.merge(family_df, on="Material", how="left")

        # Materials not embedded (edge case: added after encode step) → defaults
        # family_id stays as NaN/None for singletons — no fillna needed
        family_df["family_size"]           = family_df["family_size"].fillna(1).astype(int)
        family_df["is_duplicate_flag"]     = family_df["is_duplicate_flag"].fillna(False)
        family_df["top_similar_materials"] = family_df["top_similar_materials"].apply(
            lambda x: x if isinstance(x, list) else []
        )
        family_df["top_similar_scores"]    = family_df["top_similar_scores"].apply(
            lambda x: x if isinstance(x, list) else []
        )

        return family_df.reset_index(drop=True)
