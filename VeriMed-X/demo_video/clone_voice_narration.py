"""Generate tab-by-tab walkthrough narration in the user's cloned voice via Qwen/Qwen3-TTS."""

import os
import shutil
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from gradio_client import Client, handle_file

load_dotenv(r"d:\VerMed-X_PRO\VeriMed-X\.env")

REF_AUDIO = r"C:\Users\Lenovo\.gemini\antigravity\brain\ee8f83c3-539f-498c-93b6-bb6062c78354\scratch\voice_ref.wav"
REF_TEXT = "Hi, my name is Yash and this is my solution for the AZ4G assignment."
OUT_DIR = Path(r"d:\VerMed-X_PRO\VeriMed-X\demo_video\assets\audio_cloned")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SECTIONS = [
    (
        "01_dashboard.wav",
        "Hi, welcome to VeriMed-X. On the Dashboard, you see our clinical verification system at a glance—quick stats on verified claims, sessions, average confidence, and direct entry points into all six core modules."
    ),
    (
        "02_medical_query.wav",
        "Let's open the Medical Query tab. I'll type: Can Metformin cause Vitamin B12 deficiency, and click Verify. That calls FastAPI, running our four-agent LangGraph pipeline: Research retrieves from our 292-chunk PubMed, ICMR, and WHO corpus; Synthesizer drafts a grounded answer; Claim Extractor splits it into atomic claims; and our DeBERTa NLI verifier scores each claim."
    ),
    (
        "03_claim_breakdown.wav",
        "Here are the live results—94 percent overall confidence across 17 extracted claims, with 12 supported and 5 insufficient evidence. Clicking any claim card expands its NLI breakdown and exact PubMed or guideline evidence excerpts."
    ),
    (
        "04_claim_explorer.wav",
        "Next, in Claim Explorer, we can search our PostgreSQL and pgvector claim ledger—for example, searching metformin—to inspect stored verdicts and how medical qualifiers like population, dose, and polarity prevent false cache hits."
    ),
    (
        "05_eval_and_history.wav",
        "Finally, Evaluation tracks faithfulness and safety miss rates across our benchmark, Session History logs every past clinical query, Source Explorer inspects our PubMed, WHO, and ICMR tiers, and System Monitor verifies live FAISS, PostgreSQL, DeBERTa, and Groq health. Thanks for watching."
    ),
]

client = Client("Qwen/Qwen3-TTS", token=os.getenv("HF_TOKEN"))
for fname, text in SECTIONS:
    out_path = OUT_DIR / fname
    if out_path.exists() and out_path.stat().st_size > 10000:
        print(f"Skipping existing {fname}")
        continue
    print(f"Generating {fname} with cloned voice...")
    res = client.predict(
        ref_audio=handle_file(REF_AUDIO),
        ref_text=REF_TEXT,
        target_text=text,
        language="English",
        use_xvector_only=False,
        model_size="1.7B",
        api_name="/generate_voice_clone",
    )
    src = res[0] if isinstance(res, (list, tuple)) else res
    shutil.copy(src, out_path)
    dur_res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(out_path)],
        capture_output=True, text=True
    )
    print(f"Saved {out_path} ({dur_res.stdout.strip()}s)")
