"""
VeriMed-X — FastAPI Application Entry Point
=============================================
backend/api/main.py

Creates the FastAPI application, wires the lifespan context
(startup / shutdown), adds middleware, and mounts the router.

Run locally:
    uvicorn backend.api.main:app --reload --port 8000

Environment variables required:
    GROQ_API_KEY     Groq API key for LLM agents
    DATABASE_URL     asyncpg-compatible PostgreSQL DSN
                     e.g. postgresql://user:pass@localhost:5432/verimedx

Optional:
    INDEX_DIR        Path to FAISS + BM25 indices  (default: data/indices)
    DEVICE           cpu or cuda for DeBERTa        (default: cpu)
    RESEARCH_MODEL   Groq model for Research Agent  (default: llama-3.1-70b-versatile)
    SYNTH_MODEL      Groq model for Synthesizer     (default: llama-3.1-70b-versatile)
    CLAIM_MODEL      Groq model for Claim Extractor (default: llama-3.1-70b-versatile)
    LOG_LEVEL        Logging verbosity               (default: INFO)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config.settings import VeriMedXConfig
from backend.core.graph import get_verimedx_app
from backend.api.dependencies import ledger

# ledger singleton is in backend/api/dependencies.py (avoids circular import)

# ── Logging ──────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# LIFESPAN  (startup + shutdown)
# ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Startup (before yield):
      1. Read environment variables
      2. Build VeriMedXConfig
      3. Compile and cache the LangGraph pipeline
         (loads DeBERTa ~3-5 s and FAISS indices ~1-2 s)
      4. Connect the asyncpg connection pool

    Shutdown (after yield):
      5. Drain and close the DB connection pool

    Using lifespan (not deprecated @app.on_event) because:
      - It is the FastAPI-recommended pattern since v0.93
      - Errors during startup propagate cleanly to the process exit code
      - Resources are always released on shutdown even on error
    """
    logger.info("VeriMed-X — starting up...")

    # ── 1. Read environment ──────────────────────────────────────
    groq_api_key = os.environ.get("GROQ_API_KEY", "")
    database_url = os.environ.get("DATABASE_URL", "")

    if not groq_api_key:
        logger.error("GROQ_API_KEY not set. Set it and restart.")
        raise RuntimeError("GROQ_API_KEY environment variable is required.")

    # ── 2. Build config ──────────────────────────────────────────
    config = VeriMedXConfig(
        groq_api_key          = groq_api_key,
        index_dir             = os.getenv("INDEX_DIR", "data/indices"),
        device                = os.getenv("DEVICE", "cpu"),
        research_model        = os.getenv("RESEARCH_MODEL", "llama-3.1-70b-versatile"),
        synthesizer_model     = os.getenv("SYNTH_MODEL",    "llama-3.1-70b-versatile"),
        claim_extractor_model = os.getenv("CLAIM_MODEL",    "llama-3.1-70b-versatile"),
    )

    # ── 3. Compile pipeline (expensive) ─────────────────────────
    logger.info("Loading VeriMed-X pipeline (DeBERTa + FAISS)...")
    get_verimedx_app(config)
    logger.info("Pipeline ready.")

    # ── 4. Connect database ──────────────────────────────────────
    if database_url:
        await ledger.connect(dsn=database_url)
        logger.info("Database connection pool ready.")
    else:
        logger.warning(
            "DATABASE_URL not set. Claim ledger persistence is DISABLED. "
            "Queries will run but results will not be stored."
        )

    logger.info("VeriMed-X is ready to receive requests.")
    yield
    # ── 5. Shutdown ──────────────────────────────────────────────
    logger.info("VeriMed-X — shutting down...")
    await ledger.close()
    logger.info("Shutdown complete.")


# ─────────────────────────────────────────────────────────────────
# APPLICATION
# ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "VeriMed-X",
    description = (
        "Trustworthy Multi-Agent Medical Literature Verification with "
        "Claim-Level Evidence Grounding. "
        "Every claim in the answer is independently verified against "
        "retrieved medical literature using NLI entailment scoring."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# ── CORS ─────────────────────────────────────────────────────────
# Allow all origins in development. Restrict to your frontend domain
# in production by replacing ["*"] with ["https://your-domain.com"].
app.add_middleware(
    CORSMiddleware,
    allow_origins     = os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials = True,
    allow_methods     = ["GET", "POST"],
    allow_headers     = ["*"],
)

# ── Router ───────────────────────────────────────────────────────
app.include_router(router, prefix="/api/v1")
