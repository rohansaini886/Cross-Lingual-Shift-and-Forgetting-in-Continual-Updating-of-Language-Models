"""Inspect the downloaded datasets and write inspect_report.txt (upload that file to Claude).

Run from the folder that contains the datasets:   python inspect_datasets.py
Optional: python inspect_datasets.py <folder>
Needs: pip install pandas pyarrow
It only reads the first few thousand rows of each file, so it is fast and safe.
"""
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import pandas as pd

EXT = {".json", ".jsonl", ".csv", ".tsv", ".parquet", ".txt", ".arrow"}
SKIP_DIRS = {".cache", ".git", "__pycache__", ".ipynb_checkpoints"}
NROWS = 5000
DATE_HINTS = ("date", "time", "timestamp", "created", "publish", "year", "month")

REPORT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    REPORT.append(s)


def find_roots():
    if len(sys.argv) > 1:
        return [Path(sys.argv[1])]
    roots = [Path.cwd()]
    if Path("C:/nlp_data").exists():
        roots.append(Path("C:/nlp_data"))
    return roots


def collect(root):
    """Group data files by their first sub-folder under root."""
    groups = defaultdict(list)
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name in ("inspect_report.txt",):
            continue
        rel = p.relative_to(root)
        top = rel.parts[0] if len(rel.parts) > 1 else "(root files)"
        groups[top].append(p)
    return groups


def read_head(p, n=NROWS):
    s = p.suffix.lower()
    if s == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        batch = next(pf.iter_batches(batch_size=n))
        return batch.to_pandas(), pf.metadata.num_rows
    if s in (".csv", ".tsv"):
        sep = "\t" if s == ".tsv" else ","
        try:
            return pd.read_csv(p, sep=sep, nrows=n), None
        except Exception:
            return pd.read_csv(p, sep=sep, nrows=n, engine="python", on_bad_lines="skip"), None
    if s in (".json", ".jsonl"):
        try:
            return pd.read_json(p, lines=True, nrows=n), None
        except Exception:
            if p.stat().st_size < 300 * 1024**2:
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    data = next((v for v in data.values() if isinstance(v, list)), [data])
                return pd.DataFrame(data[:n]), len(data)
            raise
    if s == ".txt":
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = [next(f, "") .rstrip("\n") for _ in range(10)]
        return pd.DataFrame({"line": lines}), None
    if s == ".arrow":
        import pyarrow as pa
        with pa.memory_map(str(p)) as src:
            try:
                t = pa.ipc.open_stream(src).read_all()
            except Exception:
                t = pa.ipc.open_file(src).read_all()
        return t.slice(0, n).to_pandas(), t.num_rows
    raise ValueError("unsupported")


def date_report(df):
    for c in df.columns:
        name = str(c).lower()
        hinted = any(h in name for h in DATE_HINTS)
        if not hinted and df[c].dtype != object:
            continue
        try:
            if pd.api.types.is_numeric_dtype(df[c]) and not hinted:
                continue
            parsed = pd.to_datetime(df[c], errors="coerce", utc=True)
            ok = parsed.notna().mean()
            if ok > 0.8 and (hinted or ok > 0.95):
                log(f"    DATE-LIKE column '{c}': {parsed.min()} -> {parsed.max()} (in first rows; parsed {ok:.0%})")
        except Exception:
            pass
    # url columns often carry a date inside
    for c in df.columns:
        if str(c).lower() in ("url", "link", "source_url"):
            log(f"    URL column '{c}' exists (dates can sometimes be parsed from URLs), e.g. {str(df[c].iloc[0])[:100]}")


def main():
    for root in find_roots():
        log("=" * 70)
        log("ROOT:", root.resolve())
        groups = collect(root)
        if not groups:
            log("  no data files found here")
            continue
        for top, files in sorted(groups.items()):
            total = sum(f.stat().st_size for f in files)
            exts = defaultdict(int)
            for f in files:
                exts[f.suffix.lower()] += 1
            log("-" * 70)
            log(f"DATASET FOLDER: {top}  | {len(files)} data files | {total / 1024**2:.1f} MB | {dict(exts)}")
            for f in sorted(files)[:15]:
                log(f"    file: {f.relative_to(root)}  ({f.stat().st_size / 1024**2:.1f} MB)")
            if len(files) > 15:
                log(f"    ... and {len(files) - 15} more files")
            # inspect up to 3 representative files (prefer different names)
            seen, picks = set(), []
            for f in sorted(files, key=lambda x: -x.stat().st_size):
                key = f.stem.split("-")[0]
                if key not in seen:
                    seen.add(key)
                    picks.append(f)
                if len(picks) == 3:
                    break
            for f in picks:
                log(f"  >> inspecting {f.relative_to(root)}")
                try:
                    df, nrows = read_head(f)
                    log(f"    columns: {df.columns.tolist()}")
                    log(f"    rows: {nrows if nrows is not None else 'n/a (read first ' + str(len(df)) + ')'}")
                    log("    first 3 rows:")
                    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
                        log("      " + df.head(3).to_string().replace("\n", "\n      "))
                    date_report(df)
                except Exception as e:
                    log(f"    could not read: {type(e).__name__}: {str(e)[:200]}")
                    log("    " + traceback.format_exc().splitlines()[-1])
    out = Path("inspect_report.txt")
    out.write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nSaved {out.resolve()} -- upload this file to Claude.")


if __name__ == "__main__":
    main()