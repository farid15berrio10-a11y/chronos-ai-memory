"""Smoke check for OpenAI (GPT) and Gemini live API keys."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.llm import GeminiLLMProvider, OpenAILLMProvider


def main() -> None:
    settings = get_settings()

    if settings.openai_api_key.strip():
        try:
            t0 = time.perf_counter()
            oa = OpenAILLMProvider(
                api_key=settings.openai_api_key.strip(),
                model=settings.openai_model,
                embedding_model=settings.openai_embedding_model,
            )
            vec = oa.embed("Vivo en Madrid")
            facts = oa.extract_facts("Me mudé a Barcelona y trabajo en Empresa B.")
            t1 = time.perf_counter()
            print(
                f"[OpenAI] OK ({t1 - t0:.2f}s) model={oa.model} emb_dim={len(vec)} "
                f"facts={[f.fact_text for f in facts]}",
                flush=True,
            )
        except Exception as exc:
            print(f"[OpenAI] ERROR: {exc}", flush=True)
    else:
        print("[OpenAI] OPENAI_API_KEY vacía", flush=True)

    if settings.gemini_api_key.strip():
        try:
            t0 = time.perf_counter()
            gm = GeminiLLMProvider(
                api_key=settings.gemini_api_key.strip(),
                model=settings.gemini_model,
                embedding_model=settings.gemini_embedding_model,
            )
            vec = gm.embed("Vivo en Madrid")
            t1 = time.perf_counter()
            print(
                f"[Gemini] Embedding OK ({t1 - t0:.2f}s) model={gm.embedding_model} emb_dim={len(vec)}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Gemini] ERROR: {exc}", flush=True)
    else:
        print("[Gemini] GEMINI_API_KEY vacía", flush=True)


if __name__ == "__main__":
    main()
