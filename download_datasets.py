"""Download one COMPLETE dataset per language (English, Hindi, Hinglish), max 1 GB each.

Setup:   pip install huggingface_hub
Run:     python download_datasets.py                 # default output folder
         python download_datasets.py D:/nlp_data     # custom (short!) output folder
         python download_datasets.py --dry-run       # only print sizes, download nothing

How it works
- For each language there is an ordered list of candidate datasets.
- The script reads each candidate's total size from Hugging Face. The first candidate
  whose WHOLE repo is <= CAP_GB (and that actually contains data files) is downloaded
  completely. Nothing is ever cut or sampled.
- A candidate that is too big, or has no data files, is skipped with a message.

Windows note: keep the output folder path SHORT (default C:/nlp_data). Long paths such
as OneDrive\\Desktop\\... break downloads because of the 260-character limit.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

CAP_GB = 1.0
CAP = int(CAP_GB * 1024**3)
DATA_EXT = (".jsonl", ".json", ".csv", ".tsv", ".parquet", ".txt", ".arrow", ".zip", ".gz", ".xz", ".bz2")

CANDIDATES = {
    "english": [
        "heegyu/news-category-dataset",
        "stanfordnlp/sentiment140",
        "cardiffnlp/tweet_topic_single",
    ],
    "hindi": [
        "zicsx/mC4-hindi",
        "ai4bharat/IndicHeadlineGeneration",
    ],
    "hinglish": [
        "LingoIITGN/COMI-LINGUA",
    ],
}

args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY_RUN = "--dry-run" in sys.argv
if args:
    OUT = Path(args[0])
else:
    OUT = Path("/nlp_data") if sys.platform == "win32" else Path("data")

api = HfApi()


def mb(n):
    return f"{n / 1024**2:.1f} MB"


def repo_stats(repo):
    """Return (total_bytes, number_of_files, number_of_data_files)."""
    info = api.dataset_info(repo, files_metadata=True)
    files = info.siblings or []
    total = sum((s.size or 0) for s in files)
    data_files = sum(1 for s in files if s.rfilename.lower().endswith(DATA_EXT))
    return total, len(files), data_files


def choose(language, repos, stats_fn=repo_stats):
    """Return the first repo that fits the cap, or None. Prints why others were skipped."""
    for repo in repos:
        try:
            total, n_files, n_data = stats_fn(repo)
        except Exception as e:
            print(f"  {repo}: cannot read info ({type(e).__name__}: {str(e)[:120]})")
            continue
        print(f"  {repo}: {mb(total)}, {n_files} files, {n_data} data files")
        if n_data == 0:
            print("    -> skipped: no data files in the repo (data is probably loaded from elsewhere)")
        elif total > CAP:
            print(f"    -> skipped: over the {CAP_GB} GB cap")
        else:
            print("    -> fits")
            return repo, total
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Output folder:", OUT.resolve(), "| cap per dataset:", f"{CAP_GB} GB")
    summary = {}
    for language, repos in CANDIDATES.items():
        print(f"\n== {language} ==")
        picked = choose(language, repos)
        if picked is None:
            summary[language] = "NO candidate fits (all too big, empty, or unreachable)"
            continue
        repo, total = picked
        if DRY_RUN:
            summary[language] = f"would download {repo} ({mb(total)})"
            continue
        try:
            path = snapshot_download(
                repo_id=repo,
                repo_type="dataset",
                local_dir=OUT / f"{language}_{repo.split('/')[-1]}",
            )
            summary[language] = f"OK: {repo} ({mb(total)}) -> {path}"
        except Exception as e:
            summary[language] = f"FAILED: {repo}: {type(e).__name__}: {str(e)[:200]}"
    print("\n== Summary ==")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\nCheck each folder for date/timestamp columns before using it for drift.")


if __name__ == "__main__":
    main()