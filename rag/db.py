"""PostgreSQL connection (Neon in production, Docker locally)."""
from contextlib import contextmanager

from rag import config


@contextmanager
def connect():
    """Open a connection for one unit of work.

    On serverless (Vercel), each request may run on a fresh instance, so we
    connect per request and rely on Neon's *pooled* connection string, which
    shares a small number of real database connections between many requests.
    """
    if not config.DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set")
    import psycopg   # imported here so unit tests don't need a database driver
    with psycopg.connect(config.DATABASE_URL, connect_timeout=10) as conn:
        yield conn


def to_vector(values: list[float]) -> str:
    """pgvector accepts vectors as text like '[0.1,0.2,0.3]'."""
    return "[" + ",".join(f"{v:.7f}" for v in values) + "]"
