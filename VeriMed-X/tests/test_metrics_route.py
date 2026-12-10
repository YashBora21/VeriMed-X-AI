"""Regression test for /api/v1/metrics when safety_misses is NULL (0 priority claims)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.routes import get_metrics


@pytest.mark.asyncio
async def test_get_metrics_handles_null_safety_misses():
    mock_ledger = MagicMock()
    mock_ledger._pool = MagicMock()
    mock_ledger.get_evaluation_stats = AsyncMock(
        return_value={
            "total_claims": 17,
            "total_sessions": 1,
            "verdict_distribution": [{"verdict": "SUPPORTED", "count": 12, "pct": 70.59}],
            "safety_miss": {
                "total_priority_claims": 0,
                "safety_misses": None,
                "miss_rate_pct": None,
            },
            "confidence_by_verdict": [
                {"verdict": "SUPPORTED", "mean_confidence": 0.936, "n": 12}
            ],
            "top_sources": [],
        }
    )

    with patch("backend.api.routes.ledger", mock_ledger):
        resp = await get_metrics()

    assert resp.safety_miss.total_priority_claims == 0
    assert resp.safety_miss.safety_misses == 0
    assert resp.safety_miss.miss_rate_pct is None
