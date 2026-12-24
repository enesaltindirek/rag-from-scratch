"""PDF tablolarını kelime ve çizgi konumlarından, sütun adı değerin yanında olacak biçimde okur.

Düz metin çıkarımı `BART 15.1 19.7 38.2` gibi satırlar verir; hangi sayının hangi sütuna ait olduğu
kaybolur. Buradaki çıktı her satırı kendi başına anlamlı yapar:
`Model: BART | Jeopardy B-1: 15.1 | Jeopardy QB-1: 19.7 | MSMARCO R-L: 38.2`

Yalnızca üstünde `Table 2:` / `Tablo 2.` başlığı olan tablolar işlenir. İki biçim tanınır:
- Hücre çizgili (Word tarzı): sütunlar dikey, satırlar yatay çizgilerden gelir.
- Yalnızca yatay çizgili (makale tarzı): ilk iki çizginin arası başlıktır, sütunlar başlık
  kelimelerinin konumundan gelir.
Yapı güvenle çözülemezse tablo atlanır ve sayfanın düz metni kullanılır.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# "Table 2: ...", "Tablo 3. ..." eşleşir; "Table 2 shows ..." eşleşmez
TABLE_CAPTION_RE = re.compile(r"^(?:Table|Tablo|Çizelge)\s+[A-Z]?\d+(?:\.\d+)*\s*[.:–-]", re.IGNORECASE)
CELL_SEPARATOR = " | "

_MAX_CAPTION_GAP = 30.0  # başlık ile tablonun ilk çizgisi arasındaki en büyük boşluk (punto)
_LINE_TOLERANCE = 4.0  # üst simgeler aynı satırda kalsın
_WORD_GAP = 4.0  # aynı hücredeki kelimeler arası en büyük boşluk

Box = tuple[float, float, float, float]


def tables_in(text: str) -> set[str]:
    """Parçada başlayan veya süren tabloların adlarını döndürür (ör. `{"table 6"}`)."""
    found = (TABLE_CAPTION_RE.match(p.lstrip("[")) for p in text.split("\n\n"))
    return {" ".join(m.group(0).lower().rstrip(".:–- ").split()) for m in found if m}


@dataclass(slots=True)
class Cell:
    x0: float
    x1: float
    text: str


@dataclass(slots=True)
class Column:
    x0: float
    x1: float
    name: str


@dataclass(slots=True)
class PageTable:
    bbox: Box
    rows: list[str]
    columns: list[Column]
    grid: bool


def _overlap(a: Any, b: Any) -> float:
    return min(a.x1, b.x1) - max(a.x0, b.x0)


def _inside(word: Any, box: Box) -> bool:
    x, y = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _text_lines(words: list[Any]) -> list[list[Any]]:
    """Kelimeleri görsel satırlara ayırır; her satır soldan sağa sıralıdır."""
    lines: list[tuple[float, list[Any]]] = []
    for word in sorted(words, key=lambda w: (w[1] + w[3]) / 2):
        center = (word[1] + word[3]) / 2
        if lines and center - lines[-1][0] <= _LINE_TOLERANCE:
            lines[-1][1].append(word)
        else:
            lines.append((center, [word]))
    return [sorted(line, key=lambda w: w[0]) for _, line in lines]


def _cells(line: list[Any]) -> list[Cell]:
    cells: list[Cell] = []
    for word in line:
        if cells and word[0] - cells[-1].x1 <= _WORD_GAP:
            cells[-1].x1 = max(cells[-1].x1, word[2])
            cells[-1].text += f" {word[4]}"
        else:
            cells.append(Cell(word[0], word[2], word[4]))
    return cells


def _header_columns(lines: list[list[Any]]) -> list[Column]:
    """Çok katlı başlığı alttan yukarı birleştirir: `Jeopardy` altındaki `B-1` → `Jeopardy B-1`."""
    columns: list[Column] = []
    for line in reversed(lines):
        cells = _cells(line)
        hits = [[c for c in columns if _overlap(cell, c) > 0] for cell in cells]
        added: list[Column] = []
        for column in list(columns):
            above = [cell for cell, hit in zip(cells, hits, strict=True) if hit == [column]]
            if len(above) > 1:  # Tek alt başlık birden çok sütunu kapsıyor: sütunu böl
                columns.remove(column)
                added += [Column(c.x0, c.x1, f"{c.text} {column.name}") for c in above]
            elif above:
                column.name = f"{above[0].text} {column.name}"
                column.x0, column.x1 = min(column.x0, above[0].x0), max(column.x1, above[0].x1)
        for cell, hit in zip(cells, hits, strict=True):
            if not hit:
                added.append(Column(cell.x0, cell.x1, cell.text))
            elif len(hit) > 1:
                for column in hit:
                    if column in columns:
                        column.name = f"{cell.text} {column.name}"
        columns += added
    return sorted(columns, key=lambda c: c.x0)


def _format_row(values: list[tuple[str, str]]) -> str:
    return CELL_SEPARATOR.join(f"{name}: {text}" if name else text for name, text in values)


Row = dict[tuple[int, ...], str]


def _place_cells(line: list[Any], columns: list[Column]) -> Row:
    """Satırın hücrelerini sütun numaralarına yerleştirir. Başlığı boş satır adı sütunu `-1`'dir."""
    row: Row = {}
    for cell in _cells(line):
        target = tuple(i for i, c in enumerate(columns) if _overlap(cell, c) > 1)
        if not target:
            if cell.x1 < columns[0].x0:
                target = (-1,)
            else:
                center = (cell.x0 + cell.x1) / 2
                nearest = min(columns, key=lambda c: abs((c.x0 + c.x1) / 2 - center))
                target = (columns.index(nearest),)
        row[target] = f"{row[target]} {cell.text}" if target in row else cell.text
    return row


def _merge_spanning_rows(lines: list[tuple[float, Row]]) -> list[Row]:
    """İki çizgi arasındaki satırlarda, birden çok satıra ait hücreleri o satırlara dağıtır."""
    rows = [row for _, row in lines]
    name = min((min(target) for row in rows for target in row), default=0)
    # İki satırın ortasına yazılmış ortak değer: adı yoktur ve iki komşusunda da yeri boştur
    shared: list[int] = []
    for i in range(1, len(rows) - 1):
        above, below = rows[i - 1], rows[i + 1]
        if (name,) in rows[i] or not ((name,) in above and (name,) in below):
            continue
        if not any(target in above or target in below for target in rows[i]):
            above.update(rows[i])
            below.update(rows[i])
            shared.append(i)
    rows = [row for i, row in enumerate(rows) if i not in shared]
    # Grubun tek adı varsa (ör. "(A)") gruptaki bütün satırlara aittir
    named = [row for row in rows if (name,) in row]
    if len(rows) > 1 and len(named) == 1:
        label = named[0][(name,)]
        rows = [row for row in rows if set(row) != {(name,)}]
        for row in rows:
            row[(name,)] = label
    return rows


def _ruled_rows(body: list[list[Any]], columns: list[Column], rules: list[float]) -> list[str]:
    bands: dict[int, list[tuple[float, Row]]] = {}
    for line in body:
        y = sum((w[1] + w[3]) / 2 for w in line) / len(line)
        bands.setdefault(sum(rule < y for rule in rules), []).append((y, _place_cells(line, columns)))
    placed = [row for band in bands.values() for row in _merge_spanning_rows(band)]
    cells = [text for row in placed for text in row.values()]
    if sum(any(ch.isdigit() for ch in text) for text in cells) < len(cells) / 3:
        return []  # Metin tablosu: hücreler birkaç satıra yayılır, satırlar güvenle ayrılamaz
    rows: list[str] = []
    for row in placed:
        values = []
        for target, text in sorted(row.items()):
            # Birkaç sütuna yayılan hücre hepsine aittir; satır boyu metnin sütun adı yoktur
            names = [columns[i].name for i in target if i >= 0]
            values.append((" / ".join(names) if len(names) <= 3 else "", text))
        rows.append(_format_row(values))
    return rows


def _grid_rows(words: list[Any], xs: list[float], ys: list[float]) -> list[list[str]]:
    rows = []
    for top, bottom in zip(ys, ys[1:], strict=False):
        row = []
        for left, right in zip(xs, xs[1:], strict=False):
            inside = [w for w in words if _inside(w, (left, top, right, bottom))]
            row.append(" ".join(w[4] for line in _text_lines(inside) for w in line))
        if any(row):
            rows.append(row)
    return rows


def _merge_levels(segments: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Aynı hizadaki `(konum, başlangıç, bitiş)` çizgi parçalarını, aradaki boşluk küçükse birleştirir."""
    merged: list[tuple[float, float, float]] = []
    for position, start, end in sorted(segments, key=lambda s: (round(s[0] / 2), s[1])):
        if merged and abs(merged[-1][0] - position) <= 2 and start - merged[-1][2] <= 3:
            merged[-1] = (merged[-1][0], merged[-1][1], max(merged[-1][2], end))
        else:
            merged.append((position, start, end))
    return sorted(merged)


def _distinct(values: list[float]) -> list[float]:
    kept: list[float] = []
    for value in sorted(values):
        if not kept or value - kept[-1] > 3:
            kept.append(value)
    return kept


def _page_rules(page: Any) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    horizontal: list[tuple[float, float, float]] = []
    vertical: list[tuple[float, float, float]] = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                (ax, ay), (bx, by) = item[1], item[2]
                boxes = [(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))]
            elif item[0] == "re":
                x0, y0, x1, y1 = item[1]
                boxes = [(x0, y0, x1, y1)]
                if x1 - x0 > 2 and y1 - y0 > 2 and drawing.get("color") is not None:
                    boxes = [(x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)]
            else:
                continue
            for x0, y0, x1, y1 in boxes:
                if y1 - y0 <= 2 and x1 - x0 > 2:
                    horizontal.append(((y0 + y1) / 2, x0, x1))
                elif x1 - x0 <= 2 and y1 - y0 > 2:
                    vertical.append(((x0 + x1) / 2, y0, y1))
    return _merge_levels(horizontal), _merge_levels(vertical)


def _build(
    words: list[Any],
    full: list[float],
    x0: float,
    x1: float,
    vertical: list[tuple[float, float, float]],
    inherited: list[Column] | None,
) -> PageTable | None:
    box = (x0 - 3, full[0] - 1, x1 + 3, full[-1] + 1)
    inside = [w for w in words if _inside(w, box)]
    xs = _distinct([x for x, top, bottom in vertical if x0 - 3 <= x <= x1 + 3 and top < full[-1] and bottom > full[0]])
    if len(xs) >= 3:
        cells = _grid_rows(inside, xs, full)
        if not cells:
            return None
        names = cells[0] if inherited is None else [c.name for c in inherited]
        columns = [Column(a, b, n) for a, b, n in zip(xs, xs[1:], names, strict=False)]
        body = [r for r in cells if r != names]
        rows = [_format_row([(n, t) for n, t in zip(names, r, strict=False) if t]) for r in body]
        return PageTable(box, rows, columns, True) if rows else None
    if inherited is not None or len(full) < 3:
        return None
    header = [w for w in inside if (w[1] + w[3]) / 2 < full[1]]
    body_words = [w for w in inside if (w[1] + w[3]) / 2 >= full[1]]
    columns = _header_columns(_text_lines(header))
    if len(columns) < 2 or not body_words:
        return None
    rows = _ruled_rows(_text_lines(body_words), columns, full)
    return PageTable(box, rows, columns, False) if rows else None


def find_page_tables(page: Any, blocks: list[Any], previous: PageTable | None = None) -> list[PageTable]:
    """Başlıklı tabloları bulur. `previous`: önceki sayfada kalan, bu sayfada sürebilecek tablo."""
    captions = [b for b in blocks if TABLE_CAPTION_RE.match(" ".join(str(b[4]).split()))]
    if not captions and previous is None:
        return []
    horizontal, vertical = _page_rules(page)
    if len(horizontal) < 2:
        return []
    words = page.get_text("words")
    tables: list[PageTable] = []

    def rules_from(first: tuple[float, float, float], limit: float) -> list[float]:
        same = [r for r in horizontal if abs(r[1] - first[1]) <= 4 and abs(r[2] - first[2]) <= 4]
        return _distinct([r[0] for r in same if first[0] <= r[0] < limit])

    if previous is not None:
        first = horizontal[0]
        text_above = any(b[3] < first[0] and b[1] > page.rect.height * 0.08 for b in blocks)
        full = rules_from(first, min((c[1] for c in captions), default=page.rect.height))
        if not text_above and len(full) >= 2:
            table = _build(words, full, first[1], first[2], vertical, previous.columns)
            old = [c.x0 for c in previous.columns]
            if table and len(old) == len(table.columns) and all(
                abs(a - b.x0) <= 4 for a, b in zip(old, table.columns, strict=True)
            ):
                tables.append(table)

    for caption in captions:
        below = [
            r
            for r in horizontal
            if -2 <= r[0] - caption[3] <= _MAX_CAPTION_GAP and r[1] < caption[2] and r[2] > caption[0]
        ]
        if not below:
            continue
        first = below[0]
        limit = min(
            (c[1] for c in captions if c[1] > caption[3] and c[0] < first[2] and c[2] > first[1]),
            default=page.rect.height,
        )
        full = rules_from(first, limit)
        if len(full) >= 2 and (table := _build(words, full, first[1], first[2], vertical, None)):
            tables.append(table)
    return [t for t in tables if _covers_whole_blocks(t, blocks, words)]


def _covers_whole_blocks(table: PageTable, blocks: list[Any], words: list[Any]) -> bool:
    """Metin bloğu tablonun sınırında bölünüyorsa tablo kullanılmaz; yoksa metin kaybolur ya da yinelenir."""
    numbers = {b[5] for b in blocks}
    inside = {w[5] for w in words if _inside(w, table.bbox)} & numbers
    outside = {w[5] for w in words if not _inside(w, table.bbox)}
    return bool(inside) and not inside & outside


def table_block_numbers(table: PageTable, words: list[Any]) -> set[int]:
    return {w[5] for w in words if _inside(w, table.bbox)}
