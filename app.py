import json

import streamlit as st

import rag
from guards import guard
from mock_llm import FALLBACK, REFUSAL


@st.cache_resource
def load():
    cfg = json.load(open("outputs/rag_choice.json"))
    return cfg, rag.build_store(cfg["strategy"])


cfg, store = load()
st.title("Airtel Care Desk")
if "history" not in st.session_state:
    st.session_state.history = []
question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "Blocked: " + decision
    else:
        outcome = rag.answer(question, store, cfg["k"], cfg["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append((question, outcome))
for q, o in st.session_state.history:
    st.sidebar.markdown("**Q:** " + q + "\n\n**A:** " + o)
    st.sidebar.divider()
