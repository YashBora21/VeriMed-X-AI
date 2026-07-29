"""VeriMed-X test suite.

These tests are pure-Python, no network, no Postgres, no GPU, no LLM calls.
The conftest.py installs a fake asyncpg + fake SentenceTransformer before
any backend code is imported.
"""
