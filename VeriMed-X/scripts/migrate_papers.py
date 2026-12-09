"""Backfill existing data/raw/*.json records into the PostgreSQL papers table."""

from __future__ import annotations

import asyncio
import glob
import json
import os
from pathlib import Path

import asyncpg
from dotenv import load_dotenv

load_dotenv()


async def migrate_papers(raw_dir: str = "data/raw") -> int:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set in environment")

    conn = await asyncpg.connect(dsn)
    inserted = 0
    try:
        for path in sorted(glob.glob(str(Path(raw_dir) / "*.json"))):
            if Path(path).name == "guidelines_registry.json":
                continue
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                continue
            for item in data:
                pmid = str(item.get("pmid") or "").strip() or None
                title = (item.get("title") or "").strip()
                abstract = (item.get("abstract") or "").strip()
                if not title or not abstract:
                    continue
                pub_type = (item.get("pub_type") or item.get("publication_type") or "pubmed_abstract").strip()
                year = item.get("year")
                journal = (item.get("journal") or "").strip() or None
                doi = (item.get("doi") or "").strip() or None
                res = await conn.execute(
                    """
                    INSERT INTO papers (
                        pmid, doi, title, abstract, source, source_type,
                        publication_type, authority_score, year, journal,
                        origin, is_retracted
                    )
                    VALUES ($1, $2, $3, $4, 'pubmed', 'paper', $5, 0.65, $6, $7, 'bootstrap', FALSE)
                    ON CONFLICT (pmid) DO NOTHING
                    """,
                    pmid,
                    doi,
                    title,
                    abstract,
                    pub_type,
                    int(year) if year else None,
                    journal,
                )
                if res.endswith("1"):
                    inserted += 1
    finally:
        await conn.close()
    return inserted


if __name__ == "__main__":
    count = asyncio.run(migrate_papers())
    print(f"Inserted {count} bootstrap papers into papers table.")
