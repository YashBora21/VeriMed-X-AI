"""
Verification script for Task 2 (real medical corpus).
Run from project root: python scripts/verify_corpus.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw"

required_files = [
    "pubmed_metformin_b12.json",
    "pubmed_diabetes_general.json",
    "pubmed_drug_interactions.json",
]

ok = True
for fname in required_files:
    fp = RAW / fname
    if not fp.exists():
        print(f"FAIL {fname}: missing")
        ok = False
        continue
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"FAIL {fname}: invalid JSON ({e})")
        ok = False
        continue
    if not isinstance(data, list):
        print(f"FAIL {fname}: not a JSON array")
        ok = False
        continue
    if len(data) < 6:
        print(f"FAIL {fname}: only {len(data)} records (need >=6)")
        ok = False
        continue
    for r in data:
        for key in ("pmid", "title", "abstract", "year", "url"):
            if key not in r:
                print(f"FAIL {fname}: missing '{key}' in record {r.get('pmid', '?')}")
                ok = False
        if not str(r.get("abstract", "")).strip():
            print(f"FAIL {fname}: empty abstract in record {r.get('pmid', '?')}")
            ok = False
    if ok:
        size_kb = fp.stat().st_size / 1024
        print(f"OK   {fname}: {len(data)} records, {size_kb:.1f} KB")

# Manifest
mp = RAW / "corpus_manifest.json"
if mp.exists():
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("corpus_version") and m.get("retrieval_date"):
        print(f"OK   corpus_manifest.json: v={m['corpus_version']}, date={m['retrieval_date']}")
    else:
        print("FAIL corpus_manifest.json: missing version or date")
        ok = False
else:
    print("FAIL corpus_manifest.json: missing")
    ok = False

sys.exit(0 if ok else 1)
