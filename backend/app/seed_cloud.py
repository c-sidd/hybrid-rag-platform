"""Copy locally indexed public demo documents into the private cloud schema.

Reads the target URL from an ignored env file. Never prints credentials.
"""
import argparse
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.main import DATABASE_URL


def read_target(path):
    values = dict(line.split("=", 1) for line in Path(path).read_text(encoding="utf-8").splitlines() if "=" in line and not line.startswith("#"))
    return values["DATABASE_URL"], values.get("DB_SCHEMA", "rag")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Ignored cloud env file")
    parser.add_argument("names", nargs="+", help="Exact names of public demo documents")
    args = parser.parse_args()
    target_url, target_schema = read_target(args.config)
    source = psycopg.connect(DATABASE_URL)
    target = psycopg.connect(target_url, options=f"-c search_path={target_schema},extensions,public")
    register_vector(source)
    register_vector(target)
    try:
        with target:
            for name in args.names:
                document = source.execute("SELECT id, name, created_at FROM documents WHERE name = %s AND owner_id IS NULL", (name,)).fetchone()
                if not document:
                    raise ValueError(f"Public sample not indexed locally: {name}")
                target.execute("INSERT INTO documents(id, name, created_at) VALUES (%s, %s, %s) ON CONFLICT (id) DO NOTHING", document)
                chunks = source.execute("SELECT id, document_id, page, content, embedding FROM chunks WHERE document_id = %s", (document[0],)).fetchall()
                with target.cursor() as cursor:
                    cursor.executemany("INSERT INTO chunks(id, document_id, page, content, embedding) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING", chunks)
                print(f"Copied {name}: {len(chunks)} chunks")
    finally:
        source.close()
        target.close()


if __name__ == "__main__":
    main()
