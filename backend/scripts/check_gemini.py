"""Quick smoke test for live Gemini API (chat + embeddings + structured output)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.llm import GeminiLLMProvider


def main() -> None:
    settings = get_settings()
    if not settings.gemini_api_key.strip():
        raise SystemExit("ERROR: GEMINI_API_KEY está vacía en backend/.env")

    provider = GeminiLLMProvider(
        api_key=settings.gemini_api_key.strip(),
        model=settings.gemini_model,
        embedding_model=settings.gemini_embedding_model,
    )
    t0 = time.perf_counter()
    vec = provider.embed("Vivo en Madrid")
    t1 = time.perf_counter()
    print(f"Embedding OK (model={provider.embedding_model}, dim={len(vec)}, {t1 - t0:.2f}s)", flush=True)

    facts = provider.extract_facts("Me mudé a Barcelona y trabajo en Empresa B.")
    t2 = time.perf_counter()
    print(f"Structured extraction OK (model={provider.model}, {t2 - t1:.2f}s): {[f.fact_text for f in facts]}", flush=True)


if __name__ == "__main__":
    main()
