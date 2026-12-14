import json
from pathlib import Path
import streamlit as st
from src.rag_engine import CourseRAGSystem

st.set_page_config(page_title="CourseGuard RAG Demo", layout="wide")
st.title("CourseGuard RAG: COMS E6998-007 Policy QA")
st.caption("Hybrid Retrieval (BM25 + Dense) + Reranking with Grounded Abstention")

offline_mode = st.sidebar.checkbox("Offline deterministic mode (no API key needed)", value=False)


@st.cache_resource
def get_rag(use_neural):
    return CourseRAGSystem(pdf_folder="data", use_neural=use_neural)


rag = get_rag(not offline_mode)

sample_path = Path("demo/sample_inputs.json")
samples = [item["query"] for item in json.loads(sample_path.read_text(encoding="utf-8"))] if sample_path.exists() else []
selected = st.selectbox("Sample queries:", ["Custom query"] + samples)
user_query = st.text_input("Question:", value="" if selected == "Custom query" else selected)

col1, col2 = st.columns(2)
with col1:
    baseline_mode = st.selectbox("Baseline", ["no_rag", "dense_rag"], index=0)
with col2:
    proposed_mode = st.selectbox("Proposed", ["hybrid_rerank"], index=0)

if st.button("Compare", type="primary") and user_query.strip():
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Baseline: `{baseline_mode}`")
        r1 = rag.answer(user_query, mode=baseline_mode, offline=offline_mode)
        st.metric("Latency", f"{r1['latency']} s")
        st.info(r1["answer"])
        for txt, src, score in r1["retrieved"]:
            st.markdown(f"**{src}** (`{score:.3f}`): {txt}")

    with c2:
        st.subheader(f"Proposed: `{proposed_mode}`")
        r2 = rag.answer(user_query, mode=proposed_mode, offline=offline_mode)
        st.metric("Latency", f"{r2['latency']} s")
        st.success(r2["answer"])
        for txt, src, score in r2["retrieved"]:
            st.markdown(f"**{src}** (`{score:.3f}`): {txt}")
