"""Download the public traces used by the evaluation into data/ (about 2.3 GB streamed, ~10 MB kept).

    python scripts/fetch_traces.py          # GitHub-hosted traces
    python scripts/fetch_traces.py --hf     # also Hugging Face datasets (FreeInference agents, LMCache agentic)

  Mooncake FAST'25 traces (Moonshot AI's Kimi), Apache 2.0
  GitHub Copilot coding-agent traces, 1 June 2026, Azure Public Dataset, CC-BY 4.0 (peak hour kept)
  Azure LLM inference trace, May 2024, Azure Public Dataset, CC-BY 4.0 (5-minute load curve kept)

Copilot and Azure data: Microsoft, Azure Public Dataset, licensed CC-BY 4.0.
Liu et al., "Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale", arXiv 2026.
Stojkovic et al., "DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency", HPCA 2025.
Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving", FAST 2025.
"""
import csv
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MOONCAKE = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/{}.jsonl"
COPILOT_DAY = "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/date.2026-06-01.tar.gz"
AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_{}_1week.csv"


def mooncake():
    (DATA / "mooncake").mkdir(parents=True, exist_ok=True)
    for name in ("conversation_trace", "toolagent_trace", "synthetic_trace"):
        dest = DATA / "mooncake" / f"{name}.jsonl"
        if not dest.exists():
            urllib.request.urlretrieve(MOONCAKE.format(name), dest)
        print("mooncake", name, dest.stat().st_size // 1000, "KB")


def copilot(hour_utc=11):
    sys.path.insert(0, str(ROOT))
    from humboldt.traces import extract_copilot
    dest = DATA / "copilot_hour.json"
    if dest.exists():
        print("copilot: already extracted")
        return
    with tempfile.TemporaryDirectory() as tmp:
        with urllib.request.urlopen(COPILOT_DAY) as r:
            tarfile.open(fileobj=r, mode="r|gz").extractall(tmp, filter="data")
        day = next(Path(tmp).glob("date=*"))
        print("copilot", extract_copilot(day, hour_utc, dest))


def azure(kind):
    dest = DATA / f"azure_{kind}_5min.json"
    if dest.exists():
        print("azure", kind, "already aggregated")
        return
    bins = defaultdict(lambda: [0, 0, 0])
    with urllib.request.urlopen(AZURE.format(kind)) as r:
        rows = csv.reader(io.TextIOWrapper(r, encoding="utf-8"))
        header = next(rows)
        for row in rows:
            try:
                t = datetime.fromisoformat(row[0][:19])
            except ValueError:
                continue
            k = t.strftime("%Y-%m-%d %H:") + f"{t.minute // 5 * 5:02d}"
            b = bins[k]
            b[0] += 1
            b[1] += int(row[1])
            b[2] += int(row[2])
    dest.write_text(json.dumps({"source": kind, "header": header, "bins": dict(sorted(bins.items()))}))
    print("azure", kind, len(bins), "five-minute bins")


def hugging_face(week="week_2026_06_07", days=1):
    """FreeInference agent trace (CC BY 4.0) and LMCache agentic traces (CC BY 4.0) from Hugging Face.

    Needs: pip install huggingface_hub zstandard pyarrow"""
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "harvardMadsys/freeinference_agentic_trace"
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset")
                   if f.startswith(f"release/{week}/traces/") and f.endswith(".jsonl.zst"))[:days]
    dest = DATA / "freeinference"
    dest.mkdir(exist_ok=True)
    for f in files:
        path = hf_hub_download(repo, f, repo_type="dataset", local_dir=dest)
        print("freeinference", f, Path(path).stat().st_size // 1_000_000, "MB")
    lm = "sammshen/lmcache-agentic-traces"
    for f in list_repo_files(lm, repo_type="dataset"):
        if f.endswith((".parquet", ".jsonl", ".json")) and "swe" in f.lower():
            hf_hub_download(lm, f, repo_type="dataset", local_dir=DATA / "lmcache_agentic")
            print("lmcache agentic", f)
            break


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    mooncake()
    azure("conv")
    azure("code")
    copilot()
    if "--hf" in sys.argv:
        hugging_face()
