"""Create the tables. Run once per database:  python -m scripts.setup_db"""
from pathlib import Path

from rag.db import connect


def main() -> None:
    sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    with connect() as conn:
        conn.execute(sql)
    print("Database ready: pgvector enabled, tables created (or already existed).")


if __name__ == "__main__":
    main()
