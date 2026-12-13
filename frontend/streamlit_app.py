from uuid import UUID

import httpx
import streamlit as st

from app.config import get_settings
from app.storage.phase2_files import ALLOWED, MAX_BYTES

st.set_page_config(page_title="RAGOps", page_icon="📚", layout="wide")


def api(method, path, **kwargs):
    try:
        with httpx.Client(
            base_url=get_settings().ragops_api_url,
            timeout=180,
            trust_env=False,
        ) as client:
            response = client.request(method, path, **kwargs)
        if response.is_error:
            detail = (
                response.json().get("detail") if response.status_code < 500 else None
            )
            st.error(
                detail
                if isinstance(detail, str)
                else f"Request failed ({response.status_code})."
            )
            return None
        return response.json() if response.content else True
    except httpx.RequestError:
        st.error(
            "The local RAGOps API is unavailable. Check the API and local services."
        )
    except ValueError:
        st.error("The API returned an unreadable response.")
    return None


def render_turn(turn):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.text(turn["answer"])
        if turn.get("reason"):
            st.caption(turn["reason"])
        for source in turn["sources"]:
            metadata = source["metadata"]
            title = f"{source['id']} · Page {metadata['page']}"
            with st.expander(title):
                st.text(metadata["source"])
                st.caption(
                    f"Version {metadata['version']} · Chunk {metadata['chunk_index'] + 1}"
                )
                st.text(source["text"])


def chat():
    st.header("Document chat")
    conversation_id = st.query_params.get("conversation")
    previous = None
    if conversation_id:
        try:
            conversation_id = str(UUID(conversation_id))
        except ValueError:
            st.error("The conversation link is invalid.")
            return
        previous = api("GET", f"/conversations/{conversation_id}")
        if previous:
            cursor = previous["next_before"]
            if cursor is not None:
                with st.expander("Earlier exchanges"):
                    page_key = f"earlier_{conversation_id}"
                    before = st.session_state.get(page_key)
                    if before is None and st.button("Show earlier exchanges"):
                        st.session_state[page_key] = cursor
                        st.rerun()
                    if before is not None:
                        older = api(
                            "GET",
                            f"/conversations/{conversation_id}",
                            params={"before": before},
                        )
                        if older:
                            if older["next_before"] is not None and st.button(
                                "Show older page"
                            ):
                                st.session_state[page_key] = older["next_before"]
                                st.rerun()
                            if st.button("Hide earlier exchanges"):
                                st.session_state.pop(page_key, None)
                                st.rerun()
                            for turn in older["turns"]:
                                render_turn(turn)
            for turn in previous["turns"]:
                render_turn(turn)
    else:
        st.caption("Ask a question about your knowledge base.")

    question = st.chat_input(
        "Ask about your documents",
        max_chars=2000,
        disabled=bool(conversation_id and previous is None),
    )
    if question:
        with st.spinner("Searching your documents…"):
            result = api(
                "POST",
                "/query",
                json={
                    "question": question,
                    "conversation_id": conversation_id,
                },
            )
        if result:
            st.query_params["conversation"] = result["conversation_id"]
            st.rerun()


def upload(path, file):
    if file.size > MAX_BYTES:
        st.error("Choose a file up to 10 MiB.")
        return
    result = api("POST", path, files={"file": (file.name, file.getvalue(), file.type)})
    if result:
        st.session_state["document_notice"] = (
            f"Version {result['version']} is published."
            if result["published"]
            else f"Version {result['version']} already exists in the document history."
        )
        st.rerun()


def knowledge_base():
    st.header("Knowledge base")
    if notice := st.session_state.pop("document_notice", None):
        st.success(notice)
    records = api("GET", "/documents")
    with st.form("new_document", clear_on_submit=True):
        new_file = st.file_uploader(
            "Upload a document", type=FILE_TYPES, max_upload_size=10
        )
        if st.form_submit_button("Upload", type="primary") and new_file is not None:
            upload("/documents", new_file)

    if records is None:
        return
    if not records:
        st.info("Upload a document to start building your knowledge base.")
        return
    st.dataframe(
        [
            {
                "Document": row["filename"],
                "Version": row["version"],
                "Chunks": row["chunk_count"],
            }
            for row in records
        ],
        width="stretch",
        hide_index=True,
    )
    rows = {row["document_id"]: row for row in records}
    selected = st.selectbox(
        "Manage a document",
        rows,
        index=None,
        format_func=lambda key: rows[key]["filename"],
    )
    if selected is None:
        return
    path = f"/documents/{selected}"
    if versions := api("GET", path):
        with st.expander("Version history"):
            st.dataframe(
                [
                    {
                        "Version": row["version"],
                        "Document": row["filename"],
                        "State": "Published" if row["published"] else "Superseded",
                    }
                    for row in versions
                ],
                hide_index=True,
                width="stretch",
            )
    with st.form(f"replacement_{selected}", clear_on_submit=True):
        replacement = st.file_uploader(
            "Upload a new version", type=FILE_TYPES, max_upload_size=10
        )
        if st.form_submit_button("Publish new version") and replacement is not None:
            upload(f"{path}/versions", replacement)
    with st.expander("Delete document"):
        confirmed = st.checkbox(
            "Delete every version of this document", key=f"delete_{selected}"
        )
        if st.button("Delete document", disabled=not confirmed) and api("DELETE", path):
            st.session_state["document_notice"] = "Document deleted."
            st.rerun()


FILE_TYPES = sorted(suffix.removeprefix(".") for suffix in ALLOWED)
with st.sidebar:
    st.title("RAGOps")
    page = st.radio(
        "Workspace", ["Chat", "Knowledge base"], label_visibility="collapsed"
    )
    if (
        page == "Chat"
        and st.query_params.get("conversation")
        and st.button("New conversation")
    ):
        del st.query_params["conversation"]
        st.rerun()

if page == "Chat":
    chat()
else:
    knowledge_base()
