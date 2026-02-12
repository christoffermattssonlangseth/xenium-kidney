"""
Utilities for building AnnData objects from Xenium transcript parquet exports.

Supports filtering transcripts that overlap the nucleus, or those within a
specified distance from the nucleus (e.g., <= 5 microns).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple
import os
import glob

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse


# -----------------------------
# helpers
# -----------------------------

def _list_parquet_files(path: str) -> list[str]:
    """
    Handle both:
    - a single .parquet file
    - a directory containing many parquet shards (*.parquet)

    Returns list of parquet file paths.
    """
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.parquet"))
        if len(files) == 0:
            raise FileNotFoundError(f"Directory {path} contains no .parquet files")
        return sorted(files)
    if os.path.isfile(path):
        return [path]
    raise FileNotFoundError(f"{path} is not a file or directory")


def _coerce_bool_mask(series: pd.Series) -> pd.Series:
    """Best-effort coercion of a nucleus-overlap column to boolean mask."""
    if series.dtype == bool:
        return series
    if np.issubdtype(series.dtype, np.number):
        return series.fillna(0).astype(int) == 1
    # string-like
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["1", "true", "t", "yes", "y"])
    )


def _get_available_columns(files: Sequence[str]) -> set[str]:
    """Best-effort column discovery from the first parquet file."""
    # try pyarrow schema
    try:
        import pyarrow.parquet as pq

        schema = pq.read_schema(files[0])
        return set(schema.names)
    except Exception:
        pass

    # try pandas + fastparquet (if available)
    try:
        return set(pd.read_parquet(files[0], engine="fastparquet").columns)
    except Exception:
        pass

    # fallback to pandas default engine (may be slower)
    return set(pd.read_parquet(files[0]).columns)


def _infer_distance_key_from_available(available: set[str]) -> Optional[str]:
    candidates = [
        "nucleus_distance",
        "distance_to_nucleus",
        "nucleus_distance_um",
        "distance_to_nucleus_um",
        "distance_to_nucleus_microns",
    ]
    for c in candidates:
        if c in available:
            return c
    return None


# -----------------------------
# transcripts loading
# -----------------------------

def _build_transcript_cols(
    nucleus_distance_key: Optional[str],
) -> list[str]:
    cols = ["cell_id", "feature_name", "codeword_category", "overlaps_nucleus"]
    if nucleus_distance_key is not None:
        cols.append(nucleus_distance_key)
    # de-dupe but keep order
    return list(dict.fromkeys(cols))


def _filter_transcripts(
    df: pd.DataFrame,
    *,
    nucleus_only: bool,
    allowed_categories: Iterable[str],
    max_distance_to_nucleus_um: Optional[float],
    nucleus_distance_key: Optional[str],
) -> pd.DataFrame:
    # base filter
    mask = df["codeword_category"].isin(list(allowed_categories))

    # drop UNASSIGNED codewords explicitly
    mask = mask & (~df["codeword_category"].astype(str).str.upper().eq("UNASSIGNED"))

    # drop transcripts without assigned cell IDs
    mask = mask & (~df["cell_id"].astype(str).str.upper().eq("UNASSIGNED"))

    # keep gene calls only when available
    if "is_gene" in df.columns:
        mask = mask & _coerce_bool_mask(df["is_gene"])

    if nucleus_only:
        if "overlaps_nucleus" not in df.columns:
            raise KeyError("'overlaps_nucleus' not found in transcripts")
        overlap = _coerce_bool_mask(df["overlaps_nucleus"])
        mask = mask & overlap
    elif max_distance_to_nucleus_um is not None:
        if "overlaps_nucleus" not in df.columns:
            raise KeyError("'overlaps_nucleus' not found in transcripts")
        if nucleus_distance_key is None or nucleus_distance_key not in df.columns:
            raise KeyError(
                "Nucleus distance column not found in transcripts. "
                "Set nucleus_distance_key to the correct column name."
            )
        overlap = _coerce_bool_mask(df["overlaps_nucleus"])
        dist = pd.to_numeric(df[nucleus_distance_key], errors="coerce")
        near = dist <= float(max_distance_to_nucleus_um)
        mask = mask & (overlap | near)

    df = df.loc[mask, ["cell_id", "feature_name"]].copy()
    df = df.dropna(subset=["cell_id", "feature_name"])
    return df


def _load_transcripts_polars(
    files: Sequence[str],
    *,
    nucleus_only: bool,
    allowed_categories: Iterable[str],
    max_distance_to_nucleus_um: Optional[float],
    nucleus_distance_key: Optional[str],
) -> pd.DataFrame:
    import polars as pl

    cols = _build_transcript_cols(nucleus_distance_key)
    lazy_list = []
    for f in files:
        lf = pl.scan_parquet(f).select(cols)
        lazy_list.append(lf)

    lf_all = pl.concat(lazy_list)
    df = lf_all.collect().to_pandas()
    return _filter_transcripts(
        df,
        nucleus_only=nucleus_only,
        allowed_categories=allowed_categories,
        max_distance_to_nucleus_um=max_distance_to_nucleus_um,
        nucleus_distance_key=nucleus_distance_key,
    )


def _load_transcripts_pyarrow(
    files: Sequence[str],
    *,
    nucleus_only: bool,
    allowed_categories: Iterable[str],
    max_distance_to_nucleus_um: Optional[float],
    nucleus_distance_key: Optional[str],
) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = _build_transcript_cols(nucleus_distance_key)
    tables = []
    for f in files:
        try:
            tbl = pq.read_table(f, columns=cols)
        except Exception:
            # fallback: read all columns, then subset
            tbl = pq.read_table(f)
            if cols:
                keep = [c for c in cols if c in tbl.schema.names]
                tbl = tbl.select(keep)
        tables.append(tbl)

    big_tbl = pa.concat_tables(tables, promote=True)
    df = big_tbl.to_pandas()
    return _filter_transcripts(
        df,
        nucleus_only=nucleus_only,
        allowed_categories=allowed_categories,
        max_distance_to_nucleus_um=max_distance_to_nucleus_um,
        nucleus_distance_key=nucleus_distance_key,
    )


def _load_transcripts_pandas(
    files: Sequence[str],
    *,
    nucleus_only: bool,
    allowed_categories: Iterable[str],
    max_distance_to_nucleus_um: Optional[float],
    nucleus_distance_key: Optional[str],
) -> pd.DataFrame:
    cols = _build_transcript_cols(nucleus_distance_key)
    dfs = []
    for f in files:
        try:
            # fastparquet often succeeds when pyarrow struggles
            tdf = pd.read_parquet(
                f,
                columns=cols if len(cols) > 0 else None,
                engine="fastparquet",
            )
        except Exception:
            try:
                tdf = pd.read_parquet(
                    f,
                    columns=cols if len(cols) > 0 else None,
                )
            except Exception:
                # fallback: read all columns, then subset
                tdf = pd.read_parquet(f, engine="fastparquet")
                if cols:
                    keep = [c for c in cols if c in tdf.columns]
                    tdf = tdf[keep]
        dfs.append(tdf)

    if len(dfs) == 0:
        return pd.DataFrame(columns=["cell_id", "feature_name"])

    df = pd.concat(dfs, axis=0, ignore_index=True)
    return _filter_transcripts(
        df,
        nucleus_only=nucleus_only,
        allowed_categories=allowed_categories,
        max_distance_to_nucleus_um=max_distance_to_nucleus_um,
        nucleus_distance_key=nucleus_distance_key,
    )


def _read_transcripts_fast(
    transcripts_path: str,
    *,
    nucleus_only: bool,
    allowed_categories: Iterable[str],
    max_distance_to_nucleus_um: Optional[float],
    nucleus_distance_key: Optional[str],
    debug_print_columns: bool = False,
) -> pd.DataFrame:
    """
    Robust loader for transcripts. Tries Polars -> PyArrow -> Pandas.
    Returns pandas DF with ['cell_id','feature_name'].
    """
    files = _list_parquet_files(transcripts_path)
    try:
        available = _get_available_columns(files)
    except Exception:
        available = set()
    if debug_print_columns and available:
        print(f"[debug] transcripts columns: {sorted(available)}")

    # auto-detect nucleus distance column if needed
    if max_distance_to_nucleus_um is not None and nucleus_distance_key is None:
        nucleus_distance_key = _infer_distance_key_from_available(available)

    # validate required columns
    required = ["cell_id", "feature_name", "codeword_category"]
    if nucleus_only or max_distance_to_nucleus_um is not None:
        required.append("overlaps_nucleus")
    if max_distance_to_nucleus_um is not None:
        if nucleus_distance_key is None:
            raise KeyError(
                "Could not infer nucleus distance column. "
                "Set nucleus_distance_key explicitly."
            )
        required.append(nucleus_distance_key)

    if available:
        missing = [c for c in required if c not in available]
        if missing:
            raise KeyError(
                f"Missing required columns in transcripts parquet: {missing}. "
                f"Available columns (first file): {sorted(available)}"
            )

    last_err = None
    try:
        df = _load_transcripts_polars(
            files,
            nucleus_only=nucleus_only,
            allowed_categories=allowed_categories,
            max_distance_to_nucleus_um=max_distance_to_nucleus_um,
            nucleus_distance_key=nucleus_distance_key,
        )
        if df.shape[0] > 0:
            return df
        print(f"[warn] polars returned 0 rows from {transcripts_path}, trying pyarrow...")
    except Exception as e:
        last_err = e
        print(f"[warn] polars failed on {transcripts_path}: {e}")

    try:
        df = _load_transcripts_pyarrow(
            files,
            nucleus_only=nucleus_only,
            allowed_categories=allowed_categories,
            max_distance_to_nucleus_um=max_distance_to_nucleus_um,
            nucleus_distance_key=nucleus_distance_key,
        )
        if df.shape[0] > 0:
            return df
        print(f"[warn] pyarrow returned 0 rows from {transcripts_path}, trying pandas...")
    except Exception as e:
        last_err = e
        print(f"[warn] pyarrow failed on {transcripts_path}: {e}")

    df = _load_transcripts_pandas(
        files,
        nucleus_only=nucleus_only,
        allowed_categories=allowed_categories,
        max_distance_to_nucleus_um=max_distance_to_nucleus_um,
        nucleus_distance_key=nucleus_distance_key,
    )
    if df.shape[0] == 0:
        raise RuntimeError(
            f"no transcripts passed filters in {transcripts_path}; last_err={last_err}"
        )
    return df


# -----------------------------
# cells loading
# -----------------------------

def _load_cells_any(
    cells_path: str,
    x_key: str,
    y_key: str,
    extra_obs_cols: Iterable[str],
) -> pd.DataFrame:
    """
    Load cells.parquet quickly. Try pyarrow w/ column subset first; fallback to pandas.
    Returns a pandas DF indexed by cell_id.
    """
    cols = ["cell_id", x_key, y_key, *extra_obs_cols]
    cols = list(dict.fromkeys(cols))

    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(cells_path, columns=cols)
        cells_df = tbl.to_pandas()
    except Exception as e:
        print(f"[warn] pyarrow cells loader failed: {e}")
        full_df = pd.read_parquet(cells_path)
        use_cols = [c for c in cols if c in full_df.columns]
        cells_df = full_df[use_cols].copy()

    if "cell_id" not in cells_df.columns:
        raise KeyError(f"'cell_id' not found in {cells_path}")

    return cells_df.set_index("cell_id")


# -----------------------------
# public API
# -----------------------------

def load_xenium_to_anndata(
    transcripts_path: str,
    cells_path: str,
    *,
    min_counts_per_cell: int = 100,
    min_cells_per_gene: int = 100,
    nucleus_only: bool = True,
    max_distance_to_nucleus_um: Optional[float] = None,
    nucleus_distance_key: Optional[str] = None,
    allowed_categories: Iterable[str] = ("predesigned_gene", "custom_gene"),
    x_key: str = "x_centroid",
    y_key: str = "y_centroid",
    extra_obs_cols: Iterable[str] = ("nucleus_area",),
    layer_name: str = "counts",
) -> ad.AnnData:
    """
    Build an AnnData from raw Xenium parquet exports for ONE sample.

    Parameters
    ----------
    nucleus_only
        If True, keep only transcripts overlapping the nucleus.
        If False and max_distance_to_nucleus_um is set, keep transcripts
        overlapping the nucleus OR within the given distance threshold.
    max_distance_to_nucleus_um
        Distance threshold (microns) for nucleus proximity filtering.
        Only used when nucleus_only=False.
    nucleus_distance_key
        Column name in transcripts.parquet that stores distance to nucleus.
        If None and max_distance_to_nucleus_um is set, the loader tries to infer.
    """

    df_tx = _read_transcripts_fast(
        transcripts_path,
        nucleus_only=nucleus_only,
        allowed_categories=allowed_categories,
        max_distance_to_nucleus_um=max_distance_to_nucleus_um,
        nucleus_distance_key=nucleus_distance_key,
        debug_print_columns=False,
    )

    if df_tx.empty:
        raise ValueError(f"No transcripts passed filters in {transcripts_path}")

    counts = (
        df_tx.groupby(["cell_id", "feature_name"])
        .size()
        .reset_index(name="count")
    )

    count_matrix = (
        counts.pivot(index="cell_id", columns="feature_name", values="count")
        .fillna(0)
        .astype(int)
    )

    X_sparse = sparse.csr_matrix(count_matrix.values)

    adata = ad.AnnData(X=X_sparse)
    adata.obs_names = count_matrix.index.astype(str)
    adata.var_names = count_matrix.columns.astype(str)

    adata.obs["cell_id"] = adata.obs_names
    adata.var["gene"] = adata.var_names

    # attach spatial / morphology metadata
    cells_df = _load_cells_any(cells_path, x_key, y_key, extra_obs_cols)

    for col in [x_key, y_key, *extra_obs_cols]:
        if col in cells_df.columns:
            adata.obs[col] = adata.obs_names.map(cells_df[col])
        else:
            adata.obs[col] = np.nan

    if x_key in adata.obs.columns and y_key in adata.obs.columns:
        adata.obsm["spatial"] = adata.obs[[x_key, y_key]].to_numpy()

    # stash raw counts layer
    adata.layers[layer_name] = adata.X.copy()

    # QC + basic filters
    sc.pp.calculate_qc_metrics(adata, inplace=True, percent_top=None, log1p=False)
    sc.pp.filter_cells(adata, min_counts=min_counts_per_cell)
    sc.pp.filter_genes(adata, min_cells=min_cells_per_gene)

    return adata


def load_all_xenium_runs(
    base_dir: str,
    *,
    min_counts_per_cell: int = 100,
    min_cells_per_gene: int = 100,
    nucleus_only: bool = True,
    max_distance_to_nucleus_um: Optional[float] = None,
    nucleus_distance_key: Optional[str] = None,
    allowed_categories: Iterable[str] = ("predesigned_gene", "custom_gene"),
    x_key: str = "x_centroid",
    y_key: str = "y_centroid",
    extra_obs_cols: Iterable[str] = ("nucleus_area",),
    layer_name: str = "counts",
    raise_on_error: bool = False,
    verbose: bool = True,
    join: str = "outer",
    fill_value: float = 0,
) -> Tuple[ad.AnnData, list[ad.AnnData]]:
    """
    Walk base_dir, find each sample subfolder, build AnnData, and concatenate them.
    If base_dir itself contains transcripts/cells parquet, treat it as a single sample.

    Returns
    -------
    adata_all : AnnData (concatenated union-of-genes, CSR sparse)
    adata_list : list[AnnData] (per sample)
    """
    adata_list: list[ad.AnnData] = []

    # --- allow base_dir to be a single Xenium run ---
    base_transcripts = os.path.join(base_dir, "transcripts.parquet")
    base_cells = os.path.join(base_dir, "cells.parquet")
    if (os.path.exists(base_transcripts) or os.path.isdir(base_transcripts)) and os.path.exists(base_cells):
        print(f"→ loading single run at {base_dir} ...")
        _adata_ = load_xenium_to_anndata(
            transcripts_path=base_transcripts,
            cells_path=base_cells,
            min_counts_per_cell=min_counts_per_cell,
            min_cells_per_gene=min_cells_per_gene,
            nucleus_only=nucleus_only,
            max_distance_to_nucleus_um=max_distance_to_nucleus_um,
            nucleus_distance_key=nucleus_distance_key,
            allowed_categories=allowed_categories,
            x_key=x_key,
            y_key=y_key,
            extra_obs_cols=extra_obs_cols,
            layer_name=layer_name,
        )
        sample_id = os.path.basename(os.path.normpath(base_dir))
        _adata_.obs["sample_id"] = sample_id
        adata_list.append(_adata_)

        adata_all = _adata_
        if not sparse.issparse(adata_all.X):
            adata_all.X = sparse.csr_matrix(adata_all.X)
        return adata_all, adata_list

    errors: list[str] = []

    for sample in os.listdir(base_dir):
        sample_path = os.path.join(base_dir, sample)
        if not os.path.isdir(sample_path):
            continue

        transcripts_path = os.path.join(sample_path, "transcripts.parquet")
        cells_path = os.path.join(sample_path, "cells.parquet")

        if not (os.path.exists(transcripts_path) or os.path.isdir(transcripts_path)):
            continue
        if not os.path.exists(cells_path):
            continue

        if verbose:
            print(f"→ loading {sample} ...")
        try:
            _adata_ = load_xenium_to_anndata(
                transcripts_path=transcripts_path,
                cells_path=cells_path,
                min_counts_per_cell=min_counts_per_cell,
                min_cells_per_gene=min_cells_per_gene,
                nucleus_only=nucleus_only,
                max_distance_to_nucleus_um=max_distance_to_nucleus_um,
                nucleus_distance_key=nucleus_distance_key,
                allowed_categories=allowed_categories,
                x_key=x_key,
                y_key=y_key,
                extra_obs_cols=extra_obs_cols,
                layer_name=layer_name,
            )

            parts = sample.split("__")
            sample_id = parts[2] if len(parts) >= 3 else sample
            _adata_.obs["sample_id"] = sample_id

            adata_list.append(_adata_)

        except Exception as e:
            msg = f"{sample}: {type(e).__name__}: {e}"
            errors.append(msg)
            if raise_on_error:
                raise RuntimeError(f"Failed to load {sample_path}: {e}") from e
            if verbose:
                print(f"[warn] skipping {msg}")
            continue

    if len(adata_list) == 0:
        extra = ""
        if errors:
            extra = "\\n" + "\\n".join(errors[:10])
            if len(errors) > 10:
                extra += f"\\n... ({len(errors)-10} more)"
        raise RuntimeError(f"No valid samples loaded from {base_dir}{extra}")

    adata_all = ad.concat(
        adata_list,
        join=join,
        label="sample_id",
        keys=[a.obs["sample_id"].unique()[0] for a in adata_list],
        fill_value=fill_value,
    )

    if not sparse.issparse(adata_all.X):
        adata_all.X = sparse.csr_matrix(adata_all.X)

    return adata_all, adata_list


# -----------------------------
# convenience wrappers
# -----------------------------

def load_xenium_nucleus_only(*args, **kwargs) -> ad.AnnData:
    """Convenience wrapper: nucleus-only transcripts."""
    kwargs["nucleus_only"] = True
    kwargs["max_distance_to_nucleus_um"] = None
    return load_xenium_to_anndata(*args, **kwargs)


def load_xenium_nucleus_or_distance(
    *args,
    max_distance_to_nucleus_um: float = 5.0,
    nucleus_distance_key: Optional[str] = None,
    **kwargs,
) -> ad.AnnData:
    """Convenience wrapper: nucleus OR within distance threshold."""
    kwargs["nucleus_only"] = False
    kwargs["max_distance_to_nucleus_um"] = max_distance_to_nucleus_um
    kwargs["nucleus_distance_key"] = nucleus_distance_key
    return load_xenium_to_anndata(*args, **kwargs)


def load_all_xenium_runs_nucleus_only(*args, **kwargs):
    """Convenience wrapper: nucleus-only transcripts for all runs."""
    kwargs["nucleus_only"] = True
    kwargs["max_distance_to_nucleus_um"] = None
    return load_all_xenium_runs(*args, **kwargs)


def load_all_xenium_runs_nucleus_or_distance(
    *args,
    max_distance_to_nucleus_um: float = 5.0,
    nucleus_distance_key: Optional[str] = None,
    **kwargs,
):
    """Convenience wrapper: nucleus OR within distance threshold for all runs."""
    kwargs["nucleus_only"] = False
    kwargs["max_distance_to_nucleus_um"] = max_distance_to_nucleus_um
    kwargs["nucleus_distance_key"] = nucleus_distance_key
    return load_all_xenium_runs(*args, **kwargs)
