"""Index a local, trusted sample PDF without changing the public upload cap."""
import argparse
import asyncio
import json
from pathlib import Path

from app.main import db, ingest_pdf


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if not args.path.is_file() or args.path.suffix.lower() != ".pdf":
        parser.error("Provide an existing PDF")
    with db() as conn:
        existing = conn.execute("SELECT id FROM documents WHERE name = %s", (args.path.name,)).fetchone()
    if existing:
        print(json.dumps({"id": str(existing["id"]), "name": args.path.name, "skipped": True}))
        return
    result = await ingest_pdf(args.path.read_bytes(), args.path.name)
    print(json.dumps(result))


if __name__ == "__main__":
    asyncio.run(main())
