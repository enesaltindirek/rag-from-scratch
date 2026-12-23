"""Örnek arXiv makalelerini (1706.03762v7 ve 2005.11401v4) data/docs/ altına indirir.

PDF'ler depoda tutulmaz: arXiv lisansları üçüncü kişilere yeniden dağıtım izni vermiyor.
Sürümler sabittir, çünkü `eval/` ölçümleri ve kanıt sayfaları bu dosyalara dayanır.

Yalnızca Python standart kütüphanesini kullanır; ek paket kurulumu gerektirmez.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

PAPERS: list[tuple[str, str, str]] = [
    (
        "attention_is_all_you_need_1706.03762.pdf",
        "https://arxiv.org/pdf/1706.03762v7",
        "Vaswani et al. (2017) - Attention Is All You Need",
    ),
    (
        "rag_lewis_et_al_2005.11401.pdf",
        "https://arxiv.org/pdf/2005.11401v4",
        "Lewis et al. (2020) - Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    ),
]


def download_papers(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "rag-from-scratch-educational/0.1 (https://github.com)"}

    for filename, url, title in PAPERS:
        dest = target_dir / filename
        print(f"[*] İndiriliyor: {title}\n    URL : {url}")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()

        if not data.startswith(b"%PDF-"):
            raise ValueError(f"İndirilen içerik geçerli bir PDF değil: {url}")

        dest.write_bytes(data)
        sha256 = hashlib.sha256(data).hexdigest()[:12]
        size_kb = len(data) / 1024
        print(f"    Kaydedildi: {dest} ({size_kb:.1f} KB, sha256={sha256}...)\n")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    download_papers(project_root / "data" / "docs")
