"""Compare retrievers on labeled source pages without inventing benchmark scores."""
import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request


def query(url, item, mode):
    payload = json.dumps({"document_id": item["document_id"], "question": item["question"], "mode": mode}).encode()
    request = urllib.request.Request(url + "/api/query", data=payload, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    return result, (time.perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="JSON array of questions with document_id and expected_pages")
    parser.add_argument("--url", default=os.getenv("EVAL_API_URL", "http://localhost:8000"))
    args = parser.parse_args()
    with open(args.dataset, encoding="utf-8") as file:
        items = json.load(file)
    if not items or any(not item.get("expected_pages") or not item.get("document_id") for item in items):
        parser.error("Each item needs document_id and at least one expected_pages entry")
    print("mode\tquestions\tcitation_page_hit\tp95_ms")
    for mode in ("vector", "hybrid"):
        hits, latencies = 0, []
        for item in items:
            try:
                result, duration = query(args.url, item, mode)
            except urllib.error.HTTPError as error:
                parser.error(f"API returned {error.code}: {error.read().decode()[:200]}")
            cited = {source["page"] for source in result["citations"]}
            hits += bool(cited & set(item["expected_pages"]))
            latencies.append(duration)
        p95 = sorted(latencies)[max(0, int(0.95 * (len(latencies) - 1)))]
        print(f"{mode}\t{len(items)}\t{hits / len(items):.1%}\t{p95:.0f}")
    print("Note: citation page hit is not retrieval Recall@5 or faithfulness. Add direct retrieval and claim labels for those metrics.")


if __name__ == "__main__":
    main()
