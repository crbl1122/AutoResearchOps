"""
DataFrame persistence — parquet files on local disk or GCS.

Session state carries only the file path; the DataFrame is never serialised
into the session store. `PARQUET_DIR` may be a `gs://` prefix.

CSV input/output at the pipeline's boundary (load_csv/save_csv) deliberately
does NOT go through pandas' built-in `gs://` support (which delegates to
gcsfs/fsspec). On at least one real bucket during testing, gcsfs's async
range-read prefetcher hung indefinitely — confirmed via a `faulthandler`
stack dump showing it stuck in `fsspec.asyn.sync()` waiting on a
`threading.Event` that never fired, specifically for buckets with
Hierarchical Namespace (HNS) enabled, which routes reads through gcsfs's
experimental gRPC "zonal" fast path. `gcsfs.GCSFileSystem().ls()` worked
fine (it uses the plain JSON/REST API); only range-based reads hung.

`read_csv_smart`/`write_csv_smart` sidestep this entirely for `gs://` paths
by using `google-cloud-storage` directly, with a download-to-local-temp-file
/ process / upload-from-local-temp-file pattern rather than an in-memory
buffer: `download_to_filename`/`upload_from_filename` transfer in chunks
with per-chunk retry, which matters once files are larger than the tiny
demo dataset, and it keeps the same "processing touches local disk, only
the final boundary talks to GCS" model already used for the parquet cache.
The temp file is always removed, including on error.
"""
from __future__ import annotations

import os
import tempfile

import pandas as pd

from ..config import OUTPUT_DIR, PARQUET_DIR


def _is_remote(path: str) -> bool:
    return path.startswith("gs://")


def _split_gs_path(path: str) -> tuple[str, str]:
    """Split gs://bucket/blob/path.csv into (bucket, blob/path.csv)."""
    without_scheme = path[len("gs://"):]
    bucket, _, blob = without_scheme.partition("/")
    if not bucket or not blob:
        raise ValueError(f"Malformed GCS path (need gs://bucket/path): {path!r}")
    return bucket, blob


def read_csv_smart(path: str, **read_csv_kwargs) -> pd.DataFrame:
    """Read a CSV from a local path or gs:// path into a DataFrame.

    For gs:// paths: download to a local temp file, read it with pandas,
    then remove the temp file — see module docstring for why this avoids
    gcsfs entirely.
    """
    if not _is_remote(path):
        return pd.read_csv(path, **read_csv_kwargs)

    from google.cloud import storage  # imported lazily: only needed for gs://

    bucket_name, blob_name = _split_gs_path(path)
    client = storage.Client()
    blob = client.bucket(bucket_name).blob(blob_name)

    fd, tmp_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)  # blob.download_to_filename opens it itself
    try:
        blob.download_to_filename(tmp_path)
        return pd.read_csv(tmp_path, **read_csv_kwargs)
    finally:
        os.remove(tmp_path)


def write_csv_smart(df: pd.DataFrame, path: str, **to_csv_kwargs) -> None:
    """Write a DataFrame to a local path or gs:// path.

    For gs:// paths: write to a local temp file, upload it, then remove
    the temp file — see module docstring for why this avoids gcsfs entirely.
    """
    to_csv_kwargs.setdefault("index", False)

    if not _is_remote(path):
        local_dir = os.path.dirname(path)
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)
        df.to_csv(path, **to_csv_kwargs)
        return

    from google.cloud import storage  # imported lazily: only needed for gs://

    bucket_name, blob_name = _split_gs_path(path)

    fd, tmp_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        df.to_csv(tmp_path, **to_csv_kwargs)
        client = storage.Client()
        blob = client.bucket(bucket_name).blob(blob_name)
        blob.upload_from_filename(tmp_path, content_type="text/csv")
    finally:
        os.remove(tmp_path)


def init_dirs() -> None:
    """Create local working directories. No-op for GCS prefixes."""
    for d in (PARQUET_DIR, OUTPUT_DIR):
        if not _is_remote(d):
            os.makedirs(d, exist_ok=True)


def df_to_path(df: pd.DataFrame, run_id: str) -> str:
    """Write DataFrame to a per-run parquet file and return the path."""
    init_dirs()
    path = f"{PARQUET_DIR.rstrip('/')}/{run_id}.parquet"
    df.to_parquet(path, index=False)
    return path


def path_to_df(path: str) -> pd.DataFrame:
    """Read DataFrame from a parquet file."""
    return pd.read_parquet(path)


def run_id_from_path(path: str) -> str:
    """Extract run_id from a parquet path (filename without extension)."""
    return os.path.splitext(os.path.basename(path))[0]
