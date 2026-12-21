"""Rule-aware chunking.

Tables are kept whole (header + rows) under the token budget and split into
row groups with the header repeated when they are not. Prose blocks are packed
whole: a rule is never separated from its conditioning sentence or its heading.
"""
from __future__ import annotations

from .schema import Block, Chunk


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def build_chunks(doc_id: str, blocks: list[Block], max_tokens: int = 350) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0

    def emit(text: str, bl: list[Block], kind: str = "prose", table_id: str | None = None) -> None:
        nonlocal ordinal
        body = text.strip()
        if not body:
            return
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}-c{ordinal:03d}",
                doc_id=doc_id,
                ordinal=ordinal,
                text=body,
                block_ids=[b.block_id for b in bl],
                section_path=bl[-1].section_path,
                token_count=estimate_tokens(body),
                kind=kind,  # type: ignore[arg-type]
                table_id=table_id,
            )
        )
        ordinal += 1

    cur: list[Block] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens
        if cur:
            emit("\n".join(b.clean_text for b in cur), cur)
        cur = []
        cur_tokens = 0

    i = 0
    n = len(blocks)
    while i < n:
        b = blocks[i]

        if b.kind == "table_row":
            # a table keeps any directly preceding heading(s) with it, so each
            # table chunk is self-contained and carries its section title
            heads: list[Block] = []
            if cur and all(x.kind == "heading" for x in cur):
                heads = cur
                cur, cur_tokens = [], 0
            else:
                flush()
            table_id = b.table_id
            rows: list[Block] = []
            while i < n and blocks[i].kind == "table_row" and blocks[i].table_id == table_id:
                rows.append(blocks[i])
                i += 1
            header, body = rows[0], rows[1:]
            header_tokens = estimate_tokens(header.clean_text)
            groups: list[list[Block]] = []
            group: list[Block] = []
            tok = header_tokens
            for r in body:
                rt = estimate_tokens(r.clean_text)
                if group and tok + rt > max_tokens:
                    groups.append(group)
                    group = []
                    tok = header_tokens
                group.append(r)
                tok += rt
            if group:
                groups.append(group)
            if not groups:
                groups = [[]]
            for g in groups:
                bl = heads + [header] + g
                emit("\n".join(x.clean_text for x in bl), bl, kind="table", table_id=table_id)
            continue

        if b.kind == "heading":
            flush()
            cur = [b]
            cur_tokens = estimate_tokens(b.clean_text)
            i += 1
            continue

        bt = estimate_tokens(b.clean_text)
        if cur and cur_tokens + bt > max_tokens:
            flush()
        cur.append(b)
        cur_tokens += bt
        i += 1

    flush()
    return chunks
