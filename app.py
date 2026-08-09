"""Streamlit UI for the Memory Agent. Shows the chat on the left and a live
view of stored long-term memories on the right, so you can visually see
memories accumulate and get retrieved across the conversation — this is the
part worth screen-recording for a portfolio demo.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from agent.chat_agent import MemoryAgent

st.set_page_config(page_title="Long-Horizon Memory Agent", layout="wide")
st.title("Long-Horizon Memory Agent")
st.caption("A personal assistant with persistent memory across sessions — not just RAG lookup.")

if "agent" not in st.session_state:
    st.session_state.agent = MemoryAgent()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

agent: MemoryAgent = st.session_state.agent

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat")
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("used_memories"):
                with st.expander("Memories used for this reply"):
                    for m in msg["used_memories"]:
                        st.caption(f"[{m['memory_type']}] {m['content']}")

    user_input = st.chat_input("Say something...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Thinking..."):
            result = agent.chat(user_input)
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["reply"],
            "used_memories": result["retrieved_memories"],
        })
        st.rerun()

    if st.button("End session & consolidate memory now"):
        with st.spinner("Consolidating..."):
            new_mems = agent.end_session()
        if new_mems:
            st.success(f"Saved {len(new_mems)} new long-term memories.")
        else:
            st.info("Nothing new worth remembering long-term yet.")

with col2:
    st.subheader("Stored long-term memories")
    all_mems = agent.memory.list_all()
    st.metric("Total memories stored", len(all_mems))

    semantic = [m for m in all_mems if m["memory_type"] == "semantic"]
    episodic = [m for m in all_mems if m["memory_type"] == "episodic"]
    st.write(f"**{len(semantic)}** semantic (consolidated) · **{len(episodic)}** episodic (raw)")

    st.write("---")
    for m in semantic[:15]:
        st.write(f"**[{m['importance']:.2f}]** {m['content']}")
    if not semantic:
        st.caption("No consolidated memories yet — chat a bit, then click "
                   "'End session & consolidate memory now' or reach 6 turns.")
