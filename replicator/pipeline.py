from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from .config import EmbeddingConfig, SourceTableConfig, TargetTableConfig
from .embeddings import EmbeddingClient
from .sqlserver import (
    ColumnInfo,
    create_fulltext_index,
    create_target_table,
    create_vector_index,
    drop_target_table,
    identifiers_equal,
    get_columns,
    insert_target_rows,
    read_source_batch,
    target_table_has_rows,
    truncate_target_table,
    validate_source_key,
    validate_traditional_chinese_fulltext,
    Connection,
)


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class ReplicationProgress:
    status: str
    rows_processed: int
    detail: str


def build_embedding_text(row: pd.Series, columns: list[str]) -> str:
    parts: list[str] = []
    for column in columns:
        value = row.get(column)
        if pd.isna(value):
            continue
        parts.append(str(value).strip())
    return "\n".join(part for part in parts if part)


def prepare_rows(
    df: pd.DataFrame,
    source_columns: list[ColumnInfo],
    source: SourceTableConfig,
    target: TargetTableConfig,
    embedding_config: EmbeddingConfig,
    embedding_texts: list[str],
    vectors: list[list[float] | None],
) -> list[dict[str, object]]:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows: list[dict[str, object]] = []
    copied_column_names = [c.name for c in source_columns]
    for (_, row), embedding_text, vector in zip(df.iterrows(), embedding_texts, vectors):
        output = {column: row.get(column) for column in copied_column_names}
        output[target.embedding_text_column] = embedding_text or None
        output[target.vector_column] = vector
        output["embedding_model"] = embedding_config.model_name if vector is not None else None
        output["embedding_created_at"] = now if vector is not None else None
        rows.append(output)
    return rows


def embed_non_empty_texts(
    embedder: EmbeddingClient,
    embedding_texts: list[str],
) -> tuple[list[list[float] | None], int]:
    vectors: list[list[float] | None] = [None] * len(embedding_texts)
    non_empty_positions = [index for index, text_value in enumerate(embedding_texts) if text_value.strip()]
    if not non_empty_positions:
        return vectors, 0

    non_empty_texts = [embedding_texts[index] for index in non_empty_positions]
    embedded_vectors = embedder.embed_texts(non_empty_texts)
    for index, vector in zip(non_empty_positions, embedded_vectors):
        vectors[index] = vector
    return vectors, len(non_empty_positions)


def run_replication(
    engine: Connection,
    source: SourceTableConfig,
    target: TargetTableConfig,
    embedding_config: EmbeddingConfig,
) -> Iterator[ReplicationProgress]:
    if not validate_traditional_chinese_fulltext(engine):
        raise RuntimeError("此 SQL Server 尚未安裝繁體中文全文檢索語言 LCID 1028。")

    source_columns = get_columns(engine, source.schema_name, source.table_name)
    if not source_columns:
        raise RuntimeError("找不到來源資料表，或來源資料表沒有任何欄位。")

    source_column_names = [c.name for c in source_columns]
    missing = [
        c
        for c in [source.key_column, *source.embedding_columns]
        if not any(identifiers_equal(c, source_column) for source_column in source_column_names)
    ]
    if missing:
        raise RuntimeError(f"找不到來源欄位：{', '.join(missing)}")

    yield ReplicationProgress("setup", 0, "正在驗證來源鍵值欄位")
    validate_source_key(engine, source)

    if target.load_mode == "drop_recreate":
        yield ReplicationProgress("setup", 0, "正在刪除目標資料表")
        drop_target_table(engine, target)

    yield ReplicationProgress("setup", 0, "正在建立目標資料表")
    create_target_table(engine, source_columns, source, target, embedding_config.dimensions)

    if target.load_mode == "create_only_if_empty":
        if target_table_has_rows(engine, target):
            raise RuntimeError(
                "目標資料表已經包含資料列。請改用清空後重建，或選擇空的目標資料表。"
            )
    elif target.load_mode == "truncate":
        yield ReplicationProgress("setup", 0, "正在清空目標資料表")
        truncate_target_table(engine, target)
    elif target.load_mode == "drop_recreate":
        pass
    else:
        raise RuntimeError(f"不支援的目標載入方式：{target.load_mode}")

    embedder = EmbeddingClient(embedding_config)
    rows_processed = 0
    last_key: object | None = None

    while True:
        df = read_source_batch(engine, source, last_key)
        if df.empty:
            break

        texts = [build_embedding_text(row, source.embedding_columns) for _, row in df.iterrows()]
        non_empty_count = sum(1 for text in texts if text.strip())
        empty_count = len(texts) - non_empty_count
        yield ReplicationProgress(
            "embedding",
            rows_processed,
            f"正在為 {non_empty_count} 筆資料產生 embedding；{empty_count} 筆資料的 embedding 文字為空",
        )
        vectors, embedded_count = embed_non_empty_texts(embedder, texts)

        rows = prepare_rows(df, source_columns, source, target, embedding_config, texts, vectors)
        inserted = insert_target_rows(engine, rows, source_columns, source, target)
        rows_processed += inserted
        last_key = df[source.key_column].iloc[-1]
        yield ReplicationProgress(
            "insert",
            rows_processed,
            f"已寫入 {inserted} 筆資料；已產生 embedding {embedded_count} 筆，略過空白文字 {empty_count} 筆",
        )

    yield ReplicationProgress("indexing", rows_processed, "正在建立繁體中文全文檢索索引")
    create_fulltext_index(engine, source_columns, source, target)

    if target.create_vector_index:
        yield ReplicationProgress("indexing", rows_processed, "正在建立 SQL Server 向量索引")
        create_vector_index(engine, target)

    yield ReplicationProgress("done", rows_processed, "複製作業完成")
