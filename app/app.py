import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import COMPANIES, LLM_MODEL, YEARS  # noqa: E402
from generate import answer  # noqa: E402

st.set_page_config(page_title="FinReport RAG", layout="wide")
st.title("FinReport RAG: Annual Report Q&A")
st.caption(f"TCS, Infosys, Wipro, HCLTech, Tech Mahindra | FY24 and FY25 | local LLM: {LLM_MODEL}")

with st.sidebar:
    mode = st.selectbox("Retrieval mode", ["hybrid", "hybrid_expand", "vector"])
    k = st.slider("Passages given to the LLM", 1, 6, 3)
    st.markdown("FY25 = April 2024 - March 2025. Cited pages are **PDF page numbers** "
                "(TCS FY25 pages are two-page spreads: L/R = left/right half).")

c1, c2 = st.columns(2)
company = c1.selectbox("Company", COMPANIES)
year = c2.selectbox("Year", YEARS, index=1)
q = st.text_input("Question", "What was the total turnover rate for permanent employees (BRSR)")

if st.button("Ask") and q:
    with st.spinner("Retrieving and generating (local model, can take a while on CPU)..."):
        res = answer(q, company, year, k=k, mode=mode)
    st.subheader("Answer")
    st.write(res["answer"])
    if not res["grounded"]:
        st.warning("The answer contains numbers that do not appear in the retrieved passages. "
                   "Check the sources below.")
    st.subheader("Sources (PDF page numbers)")
    for i, c in enumerate(res["sources"], 1):
        with st.expander(f"[{i}] {c['source']} page {c['page']}{c['side']}"):
            st.text(c["text"])
