from __future__ import annotations

import streamlit as st

from replicator.config import (
    FULLTEXT_TRADITIONAL_CHINESE_LCID,
    EmbeddingConfig,
    SourceTableConfig,
    SqlServerConfig,
    TargetTableConfig,
)
from replicator.pipeline import run_replication
from replicator.sqlserver import (
    get_columns,
    list_tables,
    make_engine,
    read_source_batch,
    test_connection,
    validate_traditional_chinese_fulltext,
)


st.set_page_config(page_title="MSSQL 混合搜尋資料表複製工具", layout="wide")

st.title("MSSQL 混合搜尋資料表複製工具")


LOAD_MODE_OPTIONS = {
    "create_only_if_empty": "只有目標表為空時才建立/載入",
    "truncate": "清空目標表後重新建立資料",
    "drop_recreate": "刪除並重新建立目標表",
}

PROGRESS_STATUS_LABELS = {
    "setup": "準備",
    "embedding": "向量化",
    "insert": "寫入",
    "indexing": "建立索引",
    "done": "完成",
}

VECTOR_METRIC_LABELS = {
    "cosine": "cosine（餘弦距離）",
    "euclidean": "euclidean（歐氏距離）",
    "dot": "dot（內積）",
}


def render_tutorial() -> None:
    with st.expander("使用教學：從連線到完成複製", expanded=True):
        st.markdown(
            """
### 這個工具會做什麼
此工具會從 SQL Server 來源資料表讀取資料，複製到新的目標資料表，並為你選取的文字欄位產生 embedding 向量與繁體中文全文檢索索引。完成後，目標表可同時支援關鍵字搜尋與向量相似度搜尋。

### 操作流程
1. 在左側欄輸入 SQL Server 連線資訊，按下「連線」。
2. 確認連線狀態顯示 SQL Server 已安裝繁體中文全文檢索語言 LCID 1028。
3. 選擇來源資料表，指定穩定且唯一的鍵值欄位。此欄位不可為 NULL，也不可重複。
4. 選擇要拿來產生 embedding 的文字欄位。通常選擇標題、摘要、內容、描述等可代表資料語意的欄位。
5. 設定目標 schema、目標表名、載入方式、向量欄位、全文檢索 catalog 與 embedding API。
6. 先按「預覽來源批次」確認資料內容，再按「建立目標表並開始複製」執行。

### 欄位與設定怎麼選
- 批次大小：每次讀取的資料筆數。資料表很大或 embedding API 較慢時可調小。
- 載入方式：預設模式最安全，只會在目標表沒有資料時載入。清空或刪除重建都會移除既有目標資料，需要勾選確認。
- Embedding 維度：必須和模型實際回傳的向量維度一致；若不一致，請修改維度並刪除重建目標表。
- 向量索引：只有在 SQL Server 版本支援 vector index 時才建議啟用。
"""
        )


@st.cache_resource(show_spinner=False)
def get_engine(sql_config: SqlServerConfig):
    return make_engine(sql_config)


def get_engine_from_state():
    sql_config = st.session_state.get("sql_config")
    if not sql_config:
        return None
    return get_engine(sql_config)


with st.sidebar:
    st.header("SQL Server")
    server = st.text_input("伺服器", value="192.192.3.170", help="SQL Server 主機名稱或 IP 位址。")
    port = st.number_input("連接埠", min_value=1, max_value=65535, value=1433, help="SQL Server 預設連接埠通常是 1433。")
    database = st.text_input("資料庫", value="CustomerDB", help="來源資料表所在的資料庫名稱。")
    username = st.text_input("使用者名稱", value="sa")
    password = st.text_input("密碼", type="password")

    if st.button("連線", type="primary", use_container_width=True):
        try:
            config = SqlServerConfig(
                server=server,
                port=int(port),
                database=database,
                username=username,
                password=password,
            )
            engine = get_engine(config)
            version = test_connection(engine)
            has_zh_tw = validate_traditional_chinese_fulltext(engine)
            st.session_state["sql_config"] = config
            st.session_state["server_version"] = version
            st.session_state["has_zh_tw_fulltext"] = has_zh_tw
            st.success("已連線")
        except Exception as exc:
            st.error(f"連線失敗：{exc}")

render_tutorial()

engine = get_engine_from_state()

if engine is None:
    st.info("請先在左側欄設定 SQL Server 並連線，才能繼續選擇資料表。")
    st.stop()

with st.expander("連線狀態", expanded=True):
    st.code(st.session_state.get("server_version", "已連線"))
    if st.session_state.get("has_zh_tw_fulltext"):
        st.success(f"可使用繁體中文全文檢索語言 LCID {FULLTEXT_TRADITIONAL_CHINESE_LCID}。")
    else:
        st.error(f"找不到繁體中文全文檢索語言 LCID {FULLTEXT_TRADITIONAL_CHINESE_LCID}。請先在 SQL Server 安裝全文檢索語言。")

try:
    tables = list_tables(engine)
except Exception as exc:
    st.error(f"無法載入資料表清單：{exc}")
    st.stop()

if not tables:
    st.warning("此資料庫中找不到基礎資料表。")
    st.stop()

left, right = st.columns(2)

with left:
    st.subheader("來源資料表")
    table_labels = [f"{schema}.{table}" for schema, table in tables]
    selected_label = st.selectbox("資料表", table_labels, help="選擇要複製與建立搜尋資料的來源表。")
    selected_schema, selected_table = selected_label.split(".", 1)
    columns = get_columns(engine, selected_schema, selected_table)
    column_names = [c.name for c in columns]
    text_column_names = [c.name for c in columns if c.is_text]

    key_column = st.selectbox(
        "穩定且唯一的鍵值欄位",
        column_names,
        help="批次讀取與目標表主鍵會使用此欄位。請選擇不重複、不為 NULL，且可排序的欄位，例如 ID。",
    )
    embedding_columns = st.multiselect(
        "用來計算 embedding 的欄位",
        column_names,
        default=text_column_names[: min(2, len(text_column_names))],
        help="請選擇能代表資料語意的文字欄位。空白文字仍會複製資料，但不會呼叫 embedding API。",
    )
    batch_size = st.number_input("批次大小", min_value=1, max_value=1000, value=100, step=50)

with right:
    st.subheader("目標資料表")
    target_schema = st.text_input("目標 schema", value=selected_schema)
    target_table = st.text_input("目標資料表", value=f"{selected_table}_hybrid")
    load_mode_label = st.radio(
        "載入方式",
        list(LOAD_MODE_OPTIONS.values()),
        horizontal=True,
        help="預設模式最安全；清空或刪除重建會移除目標表中的既有資料。",
    )
    vector_column = st.text_input("向量欄位", value="embedding")
    embedding_text_column = st.text_input("Embedding 文字欄位", value="embedding_text")
    fulltext_catalog = st.text_input("全文檢索 catalog", value="ft_catalog_hybrid_search")
    st.text_input("全文檢索語言", value="繁體中文（LCID 1028）", disabled=True)
    create_vector_index = st.checkbox("載入後建立向量索引", value=False, help="只有 SQL Server 支援 vector index 時才建議啟用。")
    vector_metric_label = st.selectbox("向量距離計算方式", list(VECTOR_METRIC_LABELS.values()))
    vector_metric = next(key for key, label in VECTOR_METRIC_LABELS.items() if label == vector_metric_label)

st.subheader("Embedding API")
api_left, api_right = st.columns(2)
with api_left:
    base_url = st.text_input("OpenAI 相容 API base URL", value="http://llm-proxy:4000/v1")
    model_name = st.text_input("Embedding 模型", value="embedding")
with api_right:
    api_key = st.text_input("API 金鑰", value="abcd", type="password")
    dimensions = st.number_input(
        "Embedding 維度",
        min_value=1,
        max_value=1998,
        value=1024,
        help="必須等於模型實際回傳的向量長度。",
    )

preview_col, run_col = st.columns([1, 1])

with preview_col:
    if st.button("預覽來源批次", use_container_width=True):
        try:
            source_config = SourceTableConfig(
                schema_name=selected_schema,
                table_name=selected_table,
                key_column=key_column,
                embedding_columns=embedding_columns,
                batch_size=int(batch_size),
            )
            preview = read_source_batch(engine, source_config, None)
            st.dataframe(preview, use_container_width=True)
        except Exception as exc:
            st.error(f"預覽失敗：{exc}")

with run_col:
    selected_load_mode = next(key for key, label in LOAD_MODE_OPTIONS.items() if label == load_mode_label)
    truncate_selected = selected_load_mode == "truncate"
    drop_recreate_selected = selected_load_mode == "drop_recreate"
    destructive_confirmed = True
    if truncate_selected:
        destructive_confirmed = st.checkbox("我了解這會刪除目標表中的所有資料列。")
    if drop_recreate_selected:
        destructive_confirmed = st.checkbox("我了解這會刪除目標表與所有目標索引。")

    run_disabled = (
        not embedding_columns
        or not api_key
        or not st.session_state.get("has_zh_tw_fulltext")
        or ((truncate_selected or drop_recreate_selected) and not destructive_confirmed)
    )
    if st.button("建立目標表並開始複製", type="primary", disabled=run_disabled, use_container_width=True):
        source_config = SourceTableConfig(
            schema_name=selected_schema,
            table_name=selected_table,
            key_column=key_column,
            embedding_columns=embedding_columns,
            batch_size=int(batch_size),
        )
        target_config = TargetTableConfig(
            schema_name=target_schema,
            table_name=target_table,
            load_mode=selected_load_mode,
            vector_column=vector_column,
            embedding_text_column=embedding_text_column,
            fulltext_catalog=fulltext_catalog,
            create_vector_index=create_vector_index,
            vector_metric=vector_metric,
        )
        embedding_config = EmbeddingConfig(
            base_url=base_url,
            model_name=model_name,
            api_key=api_key,
            dimensions=int(dimensions),
        )

        progress_bar = st.progress(0)
        log = st.empty()
        try:
            last_count = 0
            for progress in run_replication(engine, source_config, target_config, embedding_config):
                last_count = progress.rows_processed
                progress_bar.progress(100 if progress.status == "done" else min(95, max(5, last_count % 100)))
                status_label = PROGRESS_STATUS_LABELS.get(progress.status, progress.status)
                log.info(f"{status_label}：{progress.detail}（已處理 {progress.rows_processed} 筆）")
            st.success(f"複製完成。已處理資料列：{last_count}")
        except Exception as exc:
            st.error(f"複製失敗：{exc}")

with st.expander("產生的繁體中文全文檢索設定"):
    st.markdown(
        """
產生的全文檢索索引會在選取的文字欄位使用 `LANGUAGE 1028`，讓 SQL Server 以繁體中文斷詞方式建立索引。
此工具會先檢查 `sys.fulltext_languages`，確認環境支援 LCID 1028 後才允許執行複製。
"""
    )
