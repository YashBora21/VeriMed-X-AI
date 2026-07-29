"""
Shared pytest fixtures for VeriMed-X tests.

Strategy: install fake implementations of heavy third-party libs
(asyncpg, sentence_transformers, numpy) into sys.modules BEFORE any
backend module is imported. This way the tests can:
  - assert on every SQL query the production code emits
  - avoid loading 400 MB DeBERTa or downloading any model
  - run in < 1 s each
"""
from __future__ import annotations

import sys
import types
import asyncio
import logging
from typing import Any, Dict, List, Optional

import pytest


# ─────────────────────────────────────────────────────────────────
# 1.  FAKE asyncpg
# ─────────────────────────────────────────────────────────────────

class _FakePool:
    """Records connections handed out; tests inject a FakeConn via set_conn()."""
    def __init__(self) -> None:
        self._next_conn: Optional["_FakeConn"] = None
    def acquire(self):
        return _ConnCM(self)
    async def close(self) -> None:
        pass
    def set_type_codec(self, *a, **k) -> None:
        pass


class _ConnCM:
    def __init__(self, pool: "_FakePool") -> None:
        self._pool = pool
    async def __aenter__(self) -> "_FakeConn":
        if self._pool._next_conn is None:
            raise RuntimeError("FakePool has no next connection configured")
        return self._pool._next_conn
    async def __aexit__(self, *a) -> None:
        pass


class _FakeConn:
    """Mimics asyncpg.Connection. Subclass this in tests to record calls."""
    def __init__(self) -> None:
        self.calls: List[tuple] = []  # (method, sql, args)
    async def __aenter__(self) -> "_FakeConn":
        return self
    async def __aexit__(self, *a) -> None:
        pass
    async def fetchval(self, sql: str, *args):
        self.calls.append(("fetchval", sql, args))
        return 0
    async def fetch(self, sql: str, *args):
        self.calls.append(("fetch", sql, args))
        return []
    async def fetchrow(self, sql: str, *args):
        self.calls.append(("fetchrow", sql, args))
        return None
    async def execute(self, sql: str, *args):
        self.calls.append(("execute", sql, args))
        return ""


asyncpg = types.ModuleType("asyncpg")
asyncpg.create_pool = lambda *a, **k: asyncio.sleep(0) or _FakePool()
asyncpg.Pool = _FakePool
asyncpg.Connection = _FakeConn
sys.modules["asyncpg"] = asyncpg


# ─────────────────────────────────────────────────────────────────
# 2.  FAKE numpy (minimal — only what backend touches)
# ─────────────────────────────────────────────────────────────────

class _FakeArray:
    def __init__(self, data=()) -> None:
        self._data = list(data)
    def tolist(self) -> list:
        return list(self._data)
    def __iter__(self):
        return iter(self._data)
    def __len__(self):
        return len(self._data)

_np = types.ModuleType("numpy")
_np.ndarray = _FakeArray
_np.array = lambda x: _FakeArray(x)
# Some libs (torch in particular) reach for numpy.bool_ / numpy.number;
# provide no-op stand-ins so import-time checks don't fail.
_np.bool_ = bool
_np.number = int
_np.object_ = object
sys.modules["numpy"] = _np


# ─────────────────────────────────────────────────────────────────
# 3.  FAKE sentence_transformers
# ─────────────────────────────────────────────────────────────────

class _FakeSentenceTransformer:
    """Returns a deterministic 384-dim unit vector. Doesn't load the real model."""
    def __init__(self, *a, **k) -> None:
        pass
    def encode(self, texts, **kw):
        # Supports both str and list[str]
        if isinstance(texts, str):
            return _FakeArray([0.0] * 384)
        return [_FakeArray([0.0] * 384) for _ in texts]

_st = types.ModuleType("sentence_transformers")
_st.SentenceTransformer = _FakeSentenceTransformer
sys.modules["sentence_transformers"] = _st


# ─────────────────────────────────────────────────────────────────
# 3b.  FAKE torch + transformers
# ─────────────────────────────────────────────────────────────────
# verification_agent.py imports torch + transformers at module level
# (for the NLIVerifier class). Tests don't exercise that class directly,
# so we stub both libs enough to make the import succeed.

_torch = types.ModuleType("torch")
_torch.no_grad = lambda: __import__("contextlib").nullcontext()
_torch.tensor = lambda x, **k: x
_torch.softmax = lambda x, **k: x
_torch.device = lambda x: x
sys.modules["torch"] = _torch

_tr = types.ModuleType("transformers")

class _FakeAutoModel:
    @classmethod
    def from_pretrained(cls, *a, **k):
        class _M:
            config = type("C", (), {"id2label": {0: "entailment", 1: "neutral", 2: "contradiction"}})()
            def eval(self_): return self_
            def to(self_, d): return self_
        return _M()

class _FakeAutoTokenizer:
    @classmethod
    def from_pretrained(cls, *a, **k):
        class _T:
            def __call__(self_, premises, hypotheses, **k):
                return {"input_ids": [0]}
        return _T()

_tr.AutoModelForSequenceClassification = _FakeAutoModel
_tr.AutoTokenizer = _FakeAutoTokenizer
sys.modules["transformers"] = _tr


# ─────────────────────────────────────────────────────────────────
# 4.  Project path setup
# ─────────────────────────────────────────────────────────────────

import os
import pathlib
_PROJECT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))


# ─────────────────────────────────────────────────────────────────
# 5.  Suppress noisy logs from the modules under test
# ─────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.WARNING)


# ─────────────────────────────────────────────────────────────────
# 6.  Pytest fixtures
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_pool() -> _FakePool:
    """A fresh fake pool for each test. Use pool.set_conn(FakeConnWith...)."""
    pool = _FakePool()
    yield pool


@pytest.fixture
def ledger_with_pool(fake_pool):
    """A ClaimLedger with a fake pool injected, ready to drive via pool.set_conn()."""
    from backend.db.claim_ledger import ClaimLedger
    ledger = ClaimLedger()
    ledger._pool = fake_pool
    return ledger


def install_fake_conn(pool: _FakePool, conn: _FakeConn) -> None:
    """Make `pool.acquire()` hand out the given conn."""
    pool._next_conn = conn
