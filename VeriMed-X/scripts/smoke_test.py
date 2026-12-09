"""
VeriMed-X Phase A Smoke Test
Runs "Can Metformin cause Vitamin B12 deficiency?" through the real LangGraph pipeline.
"""
import asyncio
import logging
import os
import time
from dotenv import load_dotenv

load_dotenv()

from backend.config.settings import VeriMedXConfig
from backend.core.graph import build_graph


class _FallbackDetector(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.fired = False

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage().lower()
        if "regex" in msg or "fallback" in msg:
            self.fired = True


async def main() -> None:
    detector = _FallbackDetector()
    logging.getLogger("backend.agents.claim_extractor").addHandler(detector)

    config = VeriMedXConfig(
        groq_api_key          = os.environ["GROQ_API_KEY"],
        index_dir             = os.getenv("INDEX_DIR", "data/indices"),
        device                = os.getenv("DEVICE", "cpu"),
        research_model        = os.getenv("RESEARCH_MODEL", "openai/gpt-oss-20b"),
        synthesizer_model     = os.getenv("SYNTH_MODEL", "openai/gpt-oss-120b"),
        claim_extractor_model = os.getenv("CLAIM_MODEL", "openai/gpt-oss-20b"),
    )

    print(f"Models: research={config.research_model}, synth={config.synthesizer_model}, claim={config.claim_extractor_model}")
    app = build_graph(config)

    query = "Can Metformin cause Vitamin B12 deficiency?"
    t0 = time.perf_counter()
    final = await app.ainvoke({"query": query, "reflection_count": 0})
    elapsed = time.perf_counter() - t0

    print(f"\n=== SMOKE TEST COMPLETE ({elapsed:.2f}s) ===")
    print(f"Evidence chunks : {len(final.get('evidence', []))}")
    print(f"Draft answer    : {len(final.get('draft_answer', ''))} chars")
    print(f"Extracted claims: {len(final.get('claims', []))}")
    print(f"Regex fallback  : {detector.fired}")
    print(f"Reflections     : {final.get('reflection_count', 0)}")
    print(f"Overall conf    : {final.get('overall_confidence', 0.0):.3f}")
    print("\n--- Verdicts ---")
    for v in final.get("verdicts", []):
        print(f"[{v['claim_id']}] {v['verdict']} (conf={v['confidence']:.2f}, nli={v['nli_score']:.2f}, priority={v.get('is_priority')}) :: {v['claim_text']}")


if __name__ == "__main__":
    asyncio.run(main())
