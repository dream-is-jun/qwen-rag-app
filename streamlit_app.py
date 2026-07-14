from __future__ import annotations

import os

import streamlit as st

from rag_core import (
    MAX_FILE_SIZE_MB,
    build_rag_engine,
)


st.set_page_config(
    page_title="通义千问 RAG 知识库",
    page_icon="📚",
    layout="centered",
)


def require_password() -> None:
    """
    配置了 APP_PASSWORD 时，要求输入访问密码。
    """

    expected_password = os.getenv(
        "APP_PASSWORD",
        "",
    ).strip()

    if not expected_password:
        return

    entered_password = st.text_input(
        "请输入应用访问密码",
        type="password",
        key="app_password_input",
    )

    if entered_password != expected_password:
        st.info(
            "请输入正确的访问密码后使用应用。"
        )
        st.stop()


def convert_sources(documents) -> list[dict]:
    """
    将 Document 转成适合保存到 Session State 的字典。
    """

    return [
        {
            "content": document.page_content,
            "metadata": dict(document.metadata),
        }
        for document in documents
    ]


def display_sources(
    source_items: list[dict],
) -> None:
    """
    在网页中显示检索来源。
    """

    if not source_items:
        return

    with st.expander(
        "查看本次检索到的资料",
        expanded=False,
    ):
        for index, item in enumerate(
            source_items,
            start=1,
        ):
            metadata = item["metadata"]
            source = metadata.get(
                "source",
                "未知来源",
            )

            page = metadata.get("page")

            if isinstance(page, int):
                location = f"第 {page + 1} 页"
            else:
                location = "无页码"

            st.markdown(
                f"**资料 {index}｜"
                f"{source}｜{location}**"
            )

            st.write(item["content"])

            if index < len(source_items):
                st.divider()


require_password()


st.title("通义千问 RAG 知识库")

st.write(
    "上传一份 PDF、TXT 或 Markdown 文件，"
    "程序会构建临时向量知识库，"
    "然后使用通义千问根据文档内容回答问题。"
)

st.warning(
    "隐私提示：上传的文本会发送到阿里云百炼向量模型；"
    "问题和检索到的文本片段会发送到 qwen-plus。"
    "请勿上传敏感或机密资料。"
)

st.caption(
    "本版是基础 RAG。每个问题最好写完整，"
    "它不会自动理解“刚才那个问题”之类的上下文。"
)


# 初始化当前浏览器会话的数据
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None

if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.subheader("知识库状态")

    engine = st.session_state.rag_engine

    if engine is None:
        st.write("当前尚未构建知识库。")
    else:
        st.success("知识库已经构建")

        st.write(
            f"文件：{engine.file_name}"
        )

        st.write(
            f"原始文档数量："
            f"{engine.document_count}"
        )

        st.write(
            f"文本块数量："
            f"{engine.chunk_count}"
        )

    if st.button(
        "清空问答记录",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.rerun()

    if st.button(
        "删除当前知识库",
        use_container_width=True,
    ):
        old_engine = (
            st.session_state.rag_engine
        )

        if old_engine is not None:
            old_engine.close()

        st.session_state.rag_engine = None
        st.session_state.messages = []

        st.rerun()


uploaded_file = st.file_uploader(
    "上传知识库文件",
    type=[
        "pdf",
        "txt",
        "md",
    ],
    help=(
        f"支持 PDF、TXT、Markdown；"
        f"单个文件最大 {MAX_FILE_SIZE_MB} MB。"
    ),
    max_upload_size=MAX_FILE_SIZE_MB,
)


if st.button(
    "构建或更新知识库",
    type="primary",
    use_container_width=True,
):
    if uploaded_file is None:
        st.warning("请先选择一个文件。")

    else:
        try:
            file_bytes = (
                uploaded_file.getvalue()
            )

            with st.spinner(
                "正在读取文档、分割文本并生成向量……"
            ):
                new_engine = build_rag_engine(
                    file_name=uploaded_file.name,
                    file_bytes=file_bytes,
                    top_k=4,
                )

            old_engine = (
                st.session_state.rag_engine
            )

            if old_engine is not None:
                old_engine.close()

            st.session_state.rag_engine = (
                new_engine
            )

            st.session_state.messages = []

            st.success(
                "知识库构建成功。"
                f"共生成 "
                f"{new_engine.chunk_count} "
                f"个文本块。"
            )

        except Exception as exc:
            st.error(
                f"知识库构建失败："
                f"{type(exc).__name__}: {exc}"
            )


st.divider()


# 显示以前的问答记录
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            display_sources(
                message.get(
                    "sources",
                    [],
                )
            )


engine = st.session_state.rag_engine


if engine is None:
    st.info(
        "请先上传文件并点击“构建或更新知识库”。"
    )

else:
    question = st.chat_input(
        "请输入关于文档的问题"
    )

    if question:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        try:
            with st.spinner(
                "正在检索资料并生成答案……"
            ):
                answer, documents = (
                    engine.ask(question)
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": convert_sources(
                        documents
                    ),
                }
            )

        except Exception as exc:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"运行失败："
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                    "sources": [],
                }
            )

        st.rerun()