"""
Offline RAG quality evaluation using RAGAS.

Runs a set of test questions through the retrieval + LLM pipeline,
then scores the results with RAGAS metrics.

Usage (run from backend/):
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --dataset data/eval_dataset.json
    python scripts/evaluate_rag.py --output eval_results.json

Dataset format — JSON array of objects:
    [
      {"question": "...", "ground_truth": "..."},
      {"question": "..."}    <- ground_truth is optional
    ]

Metrics always computed (no ground truth required):
  faithfulness      — is the answer grounded in the retrieved context?
  answer_relevancy  — does the answer address what was asked?

Metrics computed when every item includes ground_truth:
  context_precision — are the most relevant chunks ranked first?
  context_recall    — were all passages needed to answer the question retrieved?
  answer_correctness— how close is the generated answer to the reference?
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# Allow `python scripts/evaluate_rag.py` from the backend/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.infrastructure.embeddings.openai_embedding import OpenAIEmbedding
from app.infrastructure.llm.openai_client import OpenAIClient
from app.infrastructure.vector_store.qdrant import QdrantVectorStore
from app.infrastructure.vector_store.dedup_store import DedupStore
from app.services.guardrails import build_system_prompt
from app.services.retrieval_service import RetrievalService

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json"


# ── Service setup ──────────────────────────────────────────────────────────────

async def _build_services():
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_format)

    embedding = OpenAIEmbedding(settings)
    await embedding.initialize()

    qdrant = QdrantVectorStore(settings)
    store = DedupStore(qdrant, db_path=settings.data_dir / "dedup.db")
    await store.initialize()

    llm = OpenAIClient(settings)
    retrieval = RetrievalService(store, embedding, settings)

    return settings, llm, retrieval


# ── Pipeline runner ────────────────────────────────────────────────────────────

async def _run_question(
    question: str,
    retrieval: RetrievalService,
    llm: OpenAIClient,
    settings,
) -> tuple[str, list[str]]:
    """Return (answer, individual_context_chunks)."""
    result = await retrieval.retrieve(question)

    # Split the formatted context block back into individual chunks.
    # RetrievalService._format_context() joins them with "\n\n---\n\n".
    contexts = [
        block.strip()
        for block in result.context_str.split("\n\n---\n\n")
        if block.strip() and "No relevant documentation" not in block
    ]

    if not contexts:
        return "No relevant documentation found.", []

    system_prompt = build_system_prompt(result.context_str)
    answer = await llm.complete(
        system_prompt=system_prompt,
        user_message=question,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )
    return answer, contexts


async def collect(dataset: list[dict]) -> list[dict]:
    """Run every question through the pipeline and collect results."""
    settings, llm, retrieval = await _build_services()

    rows: list[dict] = []
    for i, item in enumerate(dataset, 1):
        question = item["question"]
        print(f"  [{i}/{len(dataset)}] {question[:70]}", end=" ... ", flush=True)
        try:
            answer, contexts = await _run_question(question, retrieval, llm, settings)
            print("done")
        except Exception as exc:
            print(f"FAILED ({exc})")
            continue

        rows.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": item.get("ground_truth", ""),
        })

    return rows


# ── RAGAS evaluation ──────────────────────────────────────────────────────────

def ragas_evaluate(rows: list[dict]):
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.llms import llm_factory
        from ragas.embeddings import OpenAIEmbeddings as RagasEmbeddings
        from ragas.metrics import Faithfulness
        from openai import AsyncOpenAI
    except ImportError as exc:
        print(f"Missing dependency: {exc}")
        print("Run: pip install ragas datasets")
        sys.exit(1)

    settings = get_settings()
    async_client = AsyncOpenAI(api_key=settings.openai_api_key)
    llm = llm_factory("gpt-4o-mini", client=async_client)
    embeddings = RagasEmbeddings(client=async_client, model="text-embedding-3-large")

    metrics = [Faithfulness()]

    if all(r.get("ground_truth") for r in rows):
        from ragas.metrics import AnswerCorrectness, ContextPrecision, ContextRecall
        metrics += [ContextPrecision(), ContextRecall(), AnswerCorrectness()]
        print("Ground truth detected — running full metric suite.\n")
    else:
        print("No ground truth — running faithfulness only.\n")

    ds = Dataset.from_dict({
        "question": [r["question"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "contexts": [r["contexts"] for r in rows],
        "ground_truth": [r.get("ground_truth", "") for r in rows],
    })

    return evaluate(ds, metrics=metrics, llm=llm, embeddings=embeddings)


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_report(scores) -> None:
    print("\n" + "═" * 54)
    print("  RAGAS EVALUATION RESULTS")
    print("═" * 54)
    means = scores.to_pandas().mean(numeric_only=True)
    for metric, value in means.items():
        bar = "█" * round(value * 20)
        print(f"  {metric:<30} {value:.3f}  {bar}")
    print("═" * 54)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with RAGAS")
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET,
        help="Path to eval dataset JSON (default: data/eval_dataset.json)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Save per-question scores to a JSON file",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"Dataset not found: {args.dataset}")
        print('Expected: [{"question": "...", "ground_truth": "..."}]')
        sys.exit(1)

    with args.dataset.open() as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} questions from {args.dataset}\n")

    # RAGAS uses OpenAI as its evaluator LLM by default — expose the key.
    settings = get_settings()
    os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)

    print("Running pipeline...")
    rows = asyncio.run(collect(dataset))

    if not rows:
        print("No results collected — check that documents are ingested and Qdrant is running.")
        sys.exit(1)

    print(f"\nEvaluating {len(rows)} responses with RAGAS...")
    scores = ragas_evaluate(rows)
    print_report(scores)

    if args.output:
        out = {
            "aggregate": scores.to_pandas().mean(numeric_only=True).to_dict(),
            "per_question": scores.to_pandas().to_dict(orient="records"),
        }
        args.output.write_text(json.dumps(out, indent=2))
        print(f"\nPer-question scores saved to {args.output}")


if __name__ == "__main__":
    main()
