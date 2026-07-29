#!/usr/bin/env bash
# Build FAISS + BM25 search indices from corpus files in data/raw/
# Run from the project root: bash scripts/build_corpus.sh

set -e
echo "Building VeriMed-X corpus index..."
python -m backend.agents.research_agent
echo "Done. Indices written to data/indices/"
