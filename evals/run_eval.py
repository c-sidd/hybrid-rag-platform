"""Measure Recall@5, optional source support, and latency on labeled questions."""
import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, "/app")
from app.main import API_KEY, MODEL, db, embed, generate, retrieve


async def judge(client, answer, chunks):
    if not chunks:
        return False
    context = "\n\n".join(chunk["content"] for chunk in chunks)
    prompt = "Decide if EVERY factual claim in ANSWER is directly supported by SOURCE. Return only JSON with a boolean field faithful. An abstention is faithful. Do not use outside knowledge.\nSOURCE:\n" + context[:18000] + "\nANSWER:\n" + answer
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    response = await client.post(url, headers={"x-goog-api-key": API_KEY}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
    response.raise_for_status()
    raw = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    return bool(json.loads(raw)["faithful"])


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


async def with_retry(operation):
    for attempt in range(7):
        try:
            return await operation()
        except Exception as error:
            status = getattr(error, "status_code", None)
            if status is None and hasattr(error, "response"):
                status = error.response.status_code
            if status not in (429, 500, 502, 503, 504) or attempt == 6:
                raise
            await asyncio.sleep(min(120, 20 * (attempt + 1)))


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--limit", type=int, help="Run a smaller pilot")
    parser.add_argument("--judge", action="store_true", help="Generate answers and have Gemini judge source support")
    args = parser.parse_args()
    items = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    if not items or any(not item.get("expected_pages") or not item.get("document_id") for item in items):
        parser.error("Every item needs document_id and at least one expected page")
    with db() as conn:
        document_ids = {row["name"]: row["id"] for row in conn.execute("SELECT id, name FROM documents").fetchall()}
    if any(item["document_name"] not in document_ids for item in items):
        parser.error("Index every labeled document before running the evaluation")
    results = {mode: {"hits": 0, "latencies": [], "faithful": []} for mode in ("vector", "hybrid")}
    progress_path = args.dataset.parent / "judge_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if args.judge and progress_path.exists() else {}
    async with httpx.AsyncClient(timeout=90) as client:
        for index, item in enumerate(items, 1):
            for attempt in range(4):
                try:
                    vector = await embed(item["question"], "RETRIEVAL_QUERY")
                    break
                except Exception as error:
                    if getattr(error, "status_code", None) != 429 or attempt == 3:
                        raise
                    await asyncio.sleep(20 * (attempt + 1))
            for mode in results:
                started = time.perf_counter()
                chunks = retrieve(document_ids[item["document_name"]], vector, mode, item["question"])
                data = results[mode]
                data["hits"] += bool({chunk["page"] for chunk in chunks} & set(item["expected_pages"]))
                data["latencies"].append((time.perf_counter() - started) * 1000)
                if args.judge:
                    key = f"{index}:{mode}"
                    if key not in progress:
                        answer, _ = await with_retry(lambda: generate(item["question"], chunks))
                        await asyncio.sleep(3)
                        progress[key] = await with_retry(lambda: judge(client, answer, chunks))
                        progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
                        await asyncio.sleep(3)
                    data["faithful"].append(progress[key])
            if index % 10 == 0:
                print(f"Processed {index}/{len(items)}", file=sys.stderr)
            await asyncio.sleep(3)
    report = {"questions": len(items), "judge_method": "Gemini source-support judge" if args.judge else None, "modes": {mode: {"recall_at_5": data["hits"] / len(items), "retrieval_p95_ms": round(percentile(data["latencies"], 0.95), 1), "faithfulness": sum(data["faithful"]) / len(items) if args.judge else None} for mode, data in results.items()}}
    report_path = args.dataset.parent / ("faithfulness_report.json" if args.judge else "retrieval_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
