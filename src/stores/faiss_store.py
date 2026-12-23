"""FAISS (`faiss-cpu`) Vektör Deposu Adaptörü — `IndexIDMap2(IndexFlatIP)` ile ID-Güvenli Silme.

Neden `IndexIDMap2(IndexFlatIP)`?
1. L2-normalize edilmiş vektörlerde iç çarpım (`IndexFlatIP`) tam kosinüs benzerliğine eşittir.
2. Ham `IndexFlatIP`, vektörleri `0..N-1` sıralı konumlarıyla tutar; aradan silme yapıldığında
   sonraki tüm vektörlerin indeks numarası kayar ve metadata eşlemesi bozulur.
3. `faiss.IndexIDMap2`, her parçaya hiç değişmeyen monotonik bir `int64` kimlik (`add_with_ids`)
   atar. `remove_ids` çağrıldığında yalnızca silinen dokümanın `int64` kimlikleri çıkarılır;
   kalan hiçbir vektörün kimliği kaymaz ve `reconstruct(int_id)` ile vektör-chunk bütünlüğü
   doğrudan doğrulanabilir.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from src.core.chunker import Chunk
from src.stores.base import BaseVectorStore, SearchHit, chunk_to_dict, dict_to_chunk, l2_normalize


class FaissVectorStore(BaseVectorStore):
    """Diske kalıcı (`faiss.index` + `faiss_meta.json`), ID-güvenli silme destekli FAISS adaptörü."""

    def __init__(self, persist_dir: str | Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.persist_dir / "faiss.index"
        self._meta_path = self.persist_dir / "faiss_meta.json"

        self._index: faiss.IndexIDMap2 | None = None
        self._dim: int = 0
        self._next_int_id: int = 1
        self._id_to_chunk: dict[int, Chunk] = {}
        self._chunk_id_to_int_id: dict[str, int] = {}
        self._load()

    @property
    def store_name(self) -> str:
        return "faiss"

    def _init_empty_index(self, dim: int) -> faiss.IndexIDMap2:
        base = faiss.IndexFlatIP(dim)
        return faiss.IndexIDMap2(base)

    def _load(self) -> None:
        if not self._index_path.exists() or not self._meta_path.exists():
            return

        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        loaded_index = faiss.read_index(str(self._index_path))

        id_to_chunk: dict[int, Chunk] = {}
        chunk_id_to_int_id: dict[str, int] = {}
        for int_id_str, chunk_dict in meta.get("items", {}).items():
            int_id = int(int_id_str)
            chunk = dict_to_chunk(chunk_dict)
            id_to_chunk[int_id] = chunk
            chunk_id_to_int_id[chunk.chunk_id] = int_id

        if loaded_index.ntotal != len(id_to_chunk):
            raise RuntimeError(
                f"Diskteki FAISS indeksi ({loaded_index.ntotal}) ile metadata ({len(id_to_chunk)}) uyuşmuyor."
            )

        self._index = loaded_index
        self._dim = int(loaded_index.d)
        # Süreç yeniden başlatıldığında mevcut tüm int64 ID'lerden kesin olarak büyük sayaç garantisi
        min_safe_next_id = max(id_to_chunk.keys(), default=0) + 1
        saved_next_id = int(meta.get("next_int_id", min_safe_next_id))
        self._next_int_id = max(saved_next_id, min_safe_next_id)
        self._id_to_chunk = id_to_chunk
        self._chunk_id_to_int_id = chunk_id_to_int_id

    def _save(self) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            tmp_index = self._index_path.with_suffix(".tmp")
            faiss.write_index(self._index, str(tmp_index))
            tmp_index.replace(self._index_path)

        payload = {
            "dim": self._dim,
            "next_int_id": self._next_int_id,
            "items": {str(int_id): chunk_to_dict(ch) for int_id, ch in self._id_to_chunk.items()},
        }
        tmp_meta = self._meta_path.with_suffix(".tmp")
        tmp_meta.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_meta.replace(self._meta_path)

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        if not chunks:
            return 0
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk sayısı ({len(chunks)}) ile embedding şekli ({emb.shape}) uyuşmuyor."
            )

        norm_emb = np.ascontiguousarray(l2_normalize(emb), dtype=np.float32)
        dim = int(norm_emb.shape[1])

        if self._index is None:
            self._dim = dim
            self._index = self._init_empty_index(dim)
        elif self._dim != dim:
            raise ValueError(f"FAISS indeks boyutu ({self._dim}) != yeni vektör boyutu ({dim}).")

        # Aynı chunk_id zaten varsa önce eski int64 kimliğini güvenli biçimde kaldır
        overwrite_int_ids = [
            self._chunk_id_to_int_id[c.chunk_id]
            for c in chunks
            if c.chunk_id in self._chunk_id_to_int_id
        ]
        if overwrite_int_ids:
            remove_arr = np.asarray(overwrite_int_ids, dtype=np.int64)
            self._index.remove_ids(remove_arr)
            for old_int_id in overwrite_int_ids:
                old_chunk = self._id_to_chunk.pop(old_int_id, None)
                if old_chunk is not None:
                    self._chunk_id_to_int_id.pop(old_chunk.chunk_id, None)

        assigned_ids: list[int] = []
        for chunk in chunks:
            int_id = self._next_int_id
            self._next_int_id += 1
            assigned_ids.append(int_id)
            self._id_to_chunk[int_id] = chunk
            self._chunk_id_to_int_id[chunk.chunk_id] = int_id

        ids_arr = np.asarray(assigned_ids, dtype=np.int64)
        self._index.add_with_ids(norm_emb, ids_arr)
        self._save()
        return len(chunks)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        if self._index is None or not self._id_to_chunk:
            return 0

        target_int_ids = [
            int_id for int_id, chunk in self._id_to_chunk.items() if chunk.doc_hash == doc_hash
        ]
        if not target_int_ids:
            return 0

        remove_arr = np.asarray(target_int_ids, dtype=np.int64)
        removed_count = int(self._index.remove_ids(remove_arr))

        for int_id in target_int_ids:
            removed_chunk = self._id_to_chunk.pop(int_id, None)
            if removed_chunk is not None:
                self._chunk_id_to_int_id.pop(removed_chunk.chunk_id, None)

        if self._index.ntotal != len(self._id_to_chunk):
            raise RuntimeError(
                f"FAISS bütünlük hatası: ntotal={self._index.ntotal} != meta={len(self._id_to_chunk)}"
            )

        self._save()
        return removed_count

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        if self._index is None or self._index.ntotal == 0 or top_k <= 0:
            return []

        k = min(top_k, int(self._index.ntotal))
        q_norm = np.ascontiguousarray(
            l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)),
            dtype=np.float32,
        )
        scores, int_ids = self._index.search(q_norm, k)

        hits: list[SearchHit] = []
        for rank, (score, raw_id) in enumerate(zip(scores[0], int_ids[0], strict=True), start=1):
            int_id = int(raw_id)
            if int_id == -1:
                continue
            chunk = self._id_to_chunk.get(int_id)
            if chunk is None:
                raise RuntimeError(f"FAISS indeksinde yetim int64 ID bulundu: {int_id}")
            hits.append(SearchHit(chunk=chunk, score=float(score), rank=rank))
        return hits

    def verify_integrity(self) -> dict[str, object]:
        """`IndexIDMap2` içindeki vektör sayısı ve her `int64` ID'nin `reconstruct` erişimini doğrular."""
        ntotal = int(self._index.ntotal) if self._index is not None else 0
        meta_count = len(self._id_to_chunk)
        reconstruct_ok = True

        if self._index is not None and ntotal > 0:
            for int_id in self._id_to_chunk:
                vec = self._index.reconstruct(int_id)
                if vec.shape != (self._dim,):
                    reconstruct_ok = False
                    break

        return {
            "ok": (ntotal == meta_count) and reconstruct_ok,
            "faiss_ntotal": ntotal,
            "metadata_count": meta_count,
            "reconstruct_verified": reconstruct_ok,
        }

    def get_all_chunks(self) -> list[Chunk]:
        return [self._id_to_chunk[k] for k in sorted(self._id_to_chunk)]

    def count(self) -> int:
        return int(self._index.ntotal) if self._index is not None else 0

    def clear(self) -> None:
        self._index = None
        self._dim = 0
        self._next_int_id = 1
        self._id_to_chunk.clear()
        self._chunk_id_to_int_id.clear()
        for p in (self._index_path, self._meta_path):
            if p.exists():
                p.unlink()
