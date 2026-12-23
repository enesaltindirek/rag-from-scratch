"""PostgreSQL + `pgvector` Vektör Deposu Adaptörü (Opsiyonel Docker Profili + Lazy Import).

Bu modül `psycopg` ve `pgvector` paketlerini yalnızca `PgVectorStore` örneklendiğinde
(lazy-import) yükler. Böylece varsayılan yerel kurulumda PostgreSQL veya ek sürücü zorunlu olmaz.

Etkinleştirmek için:
1. `docker compose --profile pgvector up -d`
2. `pip install -r requirements-optional.txt` (veya `pip install psycopg[binary] pgvector`)
3. `.env` içinde `VECTOR_STORE=pgvector`
"""

from __future__ import annotations

import numpy as np

from src.core.chunker import Chunk
from src.core.config import Settings
from src.stores.base import BaseVectorStore, SearchHit, l2_normalize


class PgVectorUnavailableError(RuntimeError):
    """`psycopg`/`pgvector` kurulu olmadığında veya Docker PostgreSQL servisi kapalıyken fırlatılır."""


def is_pgvector_available(dsn: str | None = None) -> tuple[bool, str]:
    """Docker `pgvector` servisinin ve Python sürücülerinin hazır olup olmadığını hızlıca kontrol eder."""
    try:
        import pgvector.psycopg  # noqa: F401
        import psycopg
    except ImportError:
        return (
            False,
            "Opsiyonel 'psycopg[binary]' ve 'pgvector' paketleri kurulu değil.",
        )

    resolved_dsn = dsn or Settings.from_env().pgvector_dsn
    try:
        with psycopg.connect(resolved_dsn, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return True, "PostgreSQL + pgvector bağlantısı aktif."
    except Exception as exc:
        return False, f"PostgreSQL servisine ulaşılamadı ({resolved_dsn}): {exc}"


class PgVectorStore(BaseVectorStore):
    """PostgreSQL `vector` eklentisi üzerinde kosinüs benzerliği (`1 - (embedding <=> query)`) adaptörü."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        table_name: str = "rag_chunks",
        dimension: int = 1024,
    ) -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise PgVectorUnavailableError(
                "PgVectorStore için 'psycopg[binary]' ve 'pgvector' paketleri gereklidir. "
                "Kurulum: pip install psycopg[binary] pgvector"
            ) from exc

        if not table_name.isidentifier():
            raise ValueError(f"Geçersiz SQL tablo adı: {table_name!r}")

        self._psycopg = psycopg
        self._register_vector = register_vector
        self.dsn = dsn or Settings.from_env().pgvector_dsn
        self.table_name = table_name
        self.dimension = dimension
        self._ensure_schema()

    @property
    def store_name(self) -> str:
        return "pgvector"

    def _connect(self, *, register_vec: bool = True):
        try:
            conn = self._psycopg.connect(self.dsn, connect_timeout=5, autocommit=True)
        except Exception as exc:
            raise PgVectorUnavailableError(
                f"Docker pgvector veritabanına bağlanılamadı ({self.dsn}). "
                f"'docker compose --profile pgvector up -d' komutunun çalıştığından emin olun. Detay: {exc}"
            ) from exc
        if register_vec:
            self._register_vector(conn)
        return conn

    def _ensure_schema(self) -> None:
        with self._connect(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            self._register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        chunk_id TEXT PRIMARY KEY,
                        text TEXT NOT NULL,
                        source TEXT NOT NULL,
                        page INTEGER NOT NULL,
                        doc_hash TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        strategy TEXT NOT NULL,
                        section_heading TEXT NOT NULL DEFAULT '',
                        contextual_prefix TEXT NOT NULL DEFAULT '',
                        embedding vector({self.dimension}) NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_{self.table_name}_doc_hash
                        ON {self.table_name} (doc_hash);
                    """
                )

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        if not chunks:
            return 0
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk sayısı ({len(chunks)}) ile embedding şekli ({emb.shape}) uyuşmuyor."
            )
        norm_emb = l2_normalize(emb)

        rows = [
            (
                c.chunk_id,
                c.text,
                c.source,
                int(c.page),
                c.doc_hash,
                int(c.chunk_index),
                c.strategy,
                c.section_heading,
                c.contextual_prefix,
                vec,
            )
            for c, vec in zip(chunks, norm_emb, strict=True)
        ]

        query = f"""
            INSERT INTO {self.table_name} (
                chunk_id, text, source, page, doc_hash, chunk_index,
                strategy, section_heading, contextual_prefix, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
                text = EXCLUDED.text,
                source = EXCLUDED.source,
                page = EXCLUDED.page,
                doc_hash = EXCLUDED.doc_hash,
                chunk_index = EXCLUDED.chunk_index,
                strategy = EXCLUDED.strategy,
                section_heading = EXCLUDED.section_heading,
                contextual_prefix = EXCLUDED.contextual_prefix,
                embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(query, rows)
        return len(chunks)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self.table_name} WHERE doc_hash = %s;", (doc_hash,))
                return int(cur.rowcount or 0)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        if top_k <= 0:
            return []
        q_norm = l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(-1))
        sql = f"""
            SELECT
                chunk_id, text, source, page, doc_hash, chunk_index,
                strategy, section_heading, contextual_prefix,
                1.0 - (embedding <=> %s) AS score
            FROM {self.table_name}
            ORDER BY embedding <=> %s
            LIMIT %s;
        """
        hits: list[SearchHit] = []
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (q_norm, q_norm, int(top_k)))
                for rank, row in enumerate(cur.fetchall(), start=1):
                    chunk = Chunk(
                        chunk_id=str(row[0]),
                        text=str(row[1]),
                        source=str(row[2]),
                        page=int(row[3]),
                        doc_hash=str(row[4]),
                        chunk_index=int(row[5]),
                        strategy=str(row[6]),
                        section_heading=str(row[7]),
                        contextual_prefix=str(row[8]),
                    )
                    hits.append(SearchHit(chunk=chunk, score=float(row[9]), rank=rank))
        return hits

    def get_all_chunks(self) -> list[Chunk]:
        sql = f"""
            SELECT chunk_id, text, source, page, doc_hash, chunk_index,
                   strategy, section_heading, contextual_prefix
            FROM {self.table_name}
            ORDER BY source, chunk_index;
        """
        chunks: list[Chunk] = []
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                for row in cur.fetchall():
                    chunks.append(
                        Chunk(
                            chunk_id=str(row[0]),
                            text=str(row[1]),
                            source=str(row[2]),
                            page=int(row[3]),
                            doc_hash=str(row[4]),
                            chunk_index=int(row[5]),
                            strategy=str(row[6]),
                            section_heading=str(row[7]),
                            contextual_prefix=str(row[8]),
                        )
                    )
        return chunks

    def count(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE {self.table_name};")
