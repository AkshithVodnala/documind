import streamlit as st
import requests

API = "http://localhost:8000"

st.set_page_config(
    page_title="DocuMind",
    page_icon="📄",
    layout="centered"
)

st.title("DocuMind — AI Document Q&A")
st.caption("Upload any PDF and ask questions — answers come with source citations")

if "history" not in st.session_state:
    st.session_state.history = []
if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False
if "filename" not in st.session_state:
    st.session_state.filename = ""

with st.sidebar:
    st.header("Upload Document")
    uploaded = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded:
        if st.button("Process PDF", type="primary"):
            with st.spinner("Reading and indexing your document..."):
                try:
                    response = requests.post(
                        f"{API}/upload",
                        files={"file": (uploaded.name, uploaded, "application/pdf")}
                    )
                    if response.status_code == 200:
                        data = response.json()
                        st.success(f"Ready! {data['chunks']} chunks indexed.")
                        st.session_state.doc_loaded = True
                        st.session_state.filename = uploaded.name
                        st.session_state.history = []
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Could not connect to backend: {e}")

    if st.session_state.doc_loaded:
        st.divider()
        st.success(f"Loaded: {st.session_state.filename}")
        if st.button("Clear & upload new PDF"):
            st.session_state.doc_loaded = False
            st.session_state.history = []
            st.session_state.filename = ""
            st.rerun()

# Chat history
if not st.session_state.doc_loaded:
    st.info("Upload a PDF from the sidebar to get started.")
else:
    st.caption(f"Asking questions about: **{st.session_state.filename}**")

for question, answer, sources in st.session_state.history:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(answer)
        if sources:
            with st.expander(f"Sources ({len(sources)} chunks retrieved)"):
                for i, s in enumerate(sources):
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        st.metric("Page", s["page"])
                        st.caption(f"{s['similarity']*100:.0f}% match")
                    with col2:
                        st.caption(s["excerpt"])
                    if i < len(sources) - 1:
                        st.divider()

# Chat input
if question := st.chat_input(
    "Ask anything about your document...",
    disabled=not st.session_state.doc_loaded
):
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            try:
                response = requests.post(
                    f"{API}/ask",
                    json={"question": question, "top_k": 5}
                )
                if response.status_code == 200:
                    data = response.json()
                    st.write(data["answer"])
                    if data["sources"]:
                        with st.expander(f"Sources ({len(data['sources'])} chunks retrieved)"):
                            for i, s in enumerate(data["sources"]):
                                col1, col2 = st.columns([1, 4])
                                with col1:
                                    st.metric("Page", s["page"])
                                    st.caption(f"{s['similarity']*100:.0f}% match")
                                with col2:
                                    st.caption(s["excerpt"])
                                if i < len(data["sources"]) - 1:
                                    st.divider()
                    st.session_state.history.append(
                        (question, data["answer"], data["sources"])
                    )
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Could not connect to backend: {e}")