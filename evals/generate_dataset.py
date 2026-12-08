"""Create candidate evaluation questions with exact, machine-checkable source quotes.

Review generated labels before publishing benchmark numbers.
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import fitz
import httpx

sys.path.insert(0, "/app")
from app.main import API_KEY, MODEL, db

SOURCES = [
    ("NIST.CSWP.29.pdf", range(7, 31)),
    ("AWS+Managed+Services+Service+Level+Agreement.pdf", range(1, 7)),
]


def clean(text):
    return re.sub(r"\s+", " ", text).strip().lower()


async def candidates(client, page_text):
    prompt = (
        "Write exactly two distinct factual question-answer pairs using ONLY the text below. "
        "Return a JSON array. Each item has question, expected_answer, evidence_quote. "
        "The evidence_quote must be a verbatim contiguous span of 5 to 15 words from the text; "
        "the answer must be directly supported by that quote. Avoid page-location questions, "
        "trivial definitions, and any fact requiring another page. Keep questions specific.\n\n"
        + page_text[:12000]
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    response = await client.post(url, params={"key": API_KEY}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
    response.raise_for_status()
    raw = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(raw)


async def main():
    if not API_KEY:
        raise SystemExit("GEMINI_API_KEY is required")
    with db() as conn:
        ids = {row["name"]: str(row["id"]) for row in conn.execute("SELECT id, name FROM documents").fetchall()}
    output = Path("/app/evals/golden_dataset.json")
    dataset = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    async with httpx.AsyncClient(timeout=90) as client:
        for name, pages in SOURCES:
            if name not in ids:
                raise SystemExit(f"Index {name} first")
            pdf = fitz.open(Path("/app/documents") / name)
            for page_number in pages:
                if sum(item["document_name"] == name and item["expected_pages"] == [page_number] for item in dataset) >= 2:
                    continue
                content = pdf[page_number - 1].get_text(sort=True)
                if len(content.strip()) < 300:
                    continue
                try:
                    pairs = await candidates(client, content)
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
                    print(f"Skipping {name} page {page_number}: {str(error)[:100]}", file=sys.stderr)
                    continue
                for pair in pairs[:2]:
                    quote = pair.get("evidence_quote", "")
                    if clean(quote) not in clean(content):
                        continue
                    dataset.append({"document_id": ids[name], "document_name": name, "question": pair["question"], "expected_answer": pair["expected_answer"], "expected_pages": [page_number], "evidence_quote": quote})
                print(f"{name} page {page_number}: {len(dataset)} valid", file=sys.stderr)
                output.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
                await asyncio.sleep(3)
    output.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(dataset)} source-checked candidate questions to {output}")


if __name__ == "__main__":
    asyncio.run(main())
