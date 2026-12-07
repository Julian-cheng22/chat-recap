"""Chat Recap: Streamlit front end.  Run with:  streamlit run app.py"""
import html
import re
from urllib.parse import quote

import pandas as pd
import streamlit as st

from chatrecap import config, llm
from chatrecap.pipeline import NOT_FOUND, PipelineError, ask, recap
from chatrecap.store import Store

st.set_page_config(page_title="Chat Recap", page_icon="💬", layout="wide")

SAMPLE_CHAT = """Amy: can someone book the room for Friday?
Ben: I'll do it tonight
Amy: thanks, and Carl please send the slides by Thursday
Carl: sure, will do
Dana: I can bring snacks
Amy: great, see you all Friday at 3"""

BADGE = {"high": "🟢 High confidence", "medium": "🟡 Medium confidence",
         "low": "🔴 Low confidence – check the sources", "none": "⚪ No answer"}


@st.cache_resource(show_spinner="Loading the chat archive…")
def get_store():
    return Store()


def source_link(doc_id: str, start: int = 0, end: int = 0) -> str:
    """Relative link to this app's own source viewer for a passage."""
    return f"?doc={quote(doc_id)}&lines={start}-{end}"


# ----------------------------------------------------------------------
# Source viewer:  ?doc=<doc_id>&lines=a-b   (this is where citations point)
# ----------------------------------------------------------------------
params = st.query_params
if "doc" in params:
    store = get_store()
    doc = store.dialogue(params["doc"])
    if doc is None:
        st.error("Unknown source.")
        st.stop()
    a, b = 0, 0
    m = re.match(r"(\d+)-(\d+)", params.get("lines", ""))
    if m:
        a, b = int(m.group(1)), int(m.group(2))
    st.title(f"Source: {doc['source']} / {doc['split']} #{doc['row']}")
    st.markdown(f"[Open this row in the original dataset on Hugging Face ↗]({config.hf_url(doc['source'], doc['split'], doc['row'])})"
                f" · dataset id `{doc['orig_id']}`" + (f" · topic: *{doc['topic']}*" if doc["topic"] else ""))
    rows = []
    for i, line in enumerate(doc["dialogue"].split("\n"), 1):
        style = "background:#fff3b0;" if a <= i <= b else ""
        rows.append(f"<div style='{style}padding:2px 6px;font-family:monospace'>"
                    f"<span style='color:#888'>{i:>3}</span>&nbsp; {html.escape(line)}</div>")
    st.markdown("".join(rows), unsafe_allow_html=True)
    if a:
        st.caption(f"Highlighted: lines {a}–{b}, the passage that was cited.")
    st.markdown("**Human-written reference summary:** " + doc["summary"])
    st.stop()

# ----------------------------------------------------------------------
# Main page
# ----------------------------------------------------------------------
st.title("💬 Chat Recap")
st.caption("Retrieval-augmented summaries, action items and question answering over a 28k-conversation chat archive "
           "(SAMSum + DialogSum), served by a local LLM. Every answer links to the passages it came from.")

health = llm.health()
with st.sidebar:
    st.header("System")
    if not health.get("ollama"):
        st.error(f"The LLM server is not reachable at {config.OLLAMA_HOST}.")
        st.stop()
    missing = [m for m, ok in health.items() if m != "ollama" and not ok]
    if missing:
        st.error("Missing models: " + ", ".join(missing))
        st.stop()
    store = get_store()
    st.markdown(f"- Generator: `{config.GEN_MODEL}` (Ollama, local)\n- Embeddings: `{config.EMB_MODEL}`\n"
                f"- Archive: **{store.n_docs:,}** conversations, **{store.n_chunks:,}** passages\n"
                f"- Retrieval: BM25 (SQLite FTS5) + dense vectors, fused with RRF")
    st.divider()
    st.markdown("**How to check for hallucinations**\n\n"
                "- Each answer sentence shows the sources it cites and how much of it those sources support.\n"
                "- Click a citation to see the exact passage, highlighted, with a link to the original dataset row.\n"
                "- Action items show the chat line they came from; unverifiable items are listed separately.\n"
                "- When retrieval finds nothing close, the system says so instead of answering.")

tab_ask, tab_recap = st.tabs(["🔎 Ask the chat archive", "📝 Recap a chat"])

# ---------------- Ask ----------------
with tab_ask:
    st.write("Ask about anything people discussed in the archive, e.g. *Who is bringing cookies?* or "
             "*Why did the doctor tell Mr. Smith to quit smoking?*")
    with st.form("ask"):
        q = st.text_input("Question", max_chars=500)
        k = st.slider("Passages to retrieve", 3, 10, config.TOP_K)
        go = st.form_submit_button("Ask", type="primary")
    if go:
        try:
            with st.spinner("Retrieving passages and asking the local LLM…"):
                res = ask(store, q, k=k)
        except PipelineError as e:
            st.warning(str(e))
        except Exception as e:  # network errors, model crashes
            st.error(f"Something went wrong while answering: {e}")
        else:
            st.subheader(BADGE[res["confidence"]])
            if not res["answerable"]:
                st.info(NOT_FOUND)
                st.caption(res["reason"])
                if res.get("withheld"):
                    with st.expander("Withheld draft answer (not supported by its sources)"):
                        st.dataframe(pd.DataFrame([{"sentence": s["text"], "cites": s["sources"],
                                                    "word support": s["support"]} for s in res["withheld"]]),
                                     width="stretch")
            else:
                for s in res["sentences"]:
                    cites = " ".join(
                        f"[[{c}]]({source_link(res['passages'][c - 1].doc_id, res['passages'][c - 1].start_line, res['passages'][c - 1].end_line)})"
                        for c in s["sources"]) or "**[no citation]**"
                    flag = "" if s["supported"] else " ⚠️ *weakly supported*"
                    st.markdown(f"{s['text']} {cites}{flag}")
                st.caption(res["reason"] + (f" · {res['stats'].get('latency_s')} s" if res["stats"] else ""))
                with st.expander("Hallucination check (per sentence)"):
                    st.dataframe(pd.DataFrame([{"sentence": s["text"], "cites": s["sources"],
                                                "word support": s["support"], "supported": s["supported"]}
                                               for s in res["sentences"]]), width="stretch")
            st.markdown("#### Retrieved passages")
            for i, p in enumerate(res["passages"], 1):
                with st.expander(f"[{i}] {p.label} · similarity {p.similarity:.2f}"):
                    st.text(p.text)
                    st.markdown(f"[Open source passage]({source_link(p.doc_id, p.start_line, p.end_line)}) · "
                                f"[Original dataset row ↗]({p.url})")

# ---------------- Recap ----------------
with tab_recap:
    st.write('Paste a chat ("Name: message" per line; WhatsApp/Slack exports with timestamps work too) or upload a .txt export.')
    if "chat" not in st.session_state:
        st.session_state.chat = ""
    c1, c2 = st.columns([1, 1])
    if c1.button("Load example chat"):
        st.session_state.chat = SAMPLE_CHAT
    up = c2.file_uploader("…or upload .txt", type=["txt"], label_visibility="collapsed")
    if up is not None:
        st.session_state.chat = up.getvalue().decode("utf-8", errors="replace")
    chat = st.text_area("Chat", key="chat", height=220)
    c3, c4, c5 = st.columns(3)
    length = c3.radio("Summary length", ["short", "long"], horizontal=True)
    me = c4.text_input("Only my tasks (your name)", "")
    use_rag = c5.checkbox("Use retrieved example summaries", value=True,
                          help="Retrieves the 3 most similar archive conversations and shows their human summaries to the model as examples.")
    if st.button("Recap", type="primary"):
        try:
            with st.spinner("Retrieving similar conversations and summarising…"):
                res = recap(store, chat, length=length, k_examples=3 if use_rag else 0)
        except PipelineError as e:
            st.warning(str(e))
        except Exception as e:
            st.error(f"Something went wrong while summarising: {e}")
        else:
            for w in res["warnings"]:
                st.warning(w)
            st.subheader(BADGE[res["confidence"]])
            st.markdown(f"**Summary.** {res['summary']}")
            notes = [f"{int(res['grounding'] * 100)}% of the summary's content words occur in the chat"]
            if res["unknown_names"]:
                notes.append("⚠️ names not found in the chat: " + ", ".join(res["unknown_names"]))
            st.caption(" · ".join(notes) + f" · {res['stats'].get('latency_s')} s")

            items = res["items"]
            if me.strip():
                items = [i for i in items if me.strip().lower() in i["who"].lower()]
            verified = [i for i in items if i["verified"]]
            unverified = [i for i in items if not i["verified"]]
            st.markdown("#### Action items")
            if verified:
                df = pd.DataFrame(verified)[["who", "what", "when", "line", "evidence"]]
                st.dataframe(df, width="stretch", hide_index=True)
                st.download_button("Download CSV", df.to_csv(index=False), "action_items.csv", "text/csv")
            else:
                st.write("No verified action items." if not me.strip() else f"No verified action items for {me}.")
            if unverified:
                with st.expander(f"⚠️ {len(unverified)} item(s) the model proposed but the checks could not verify"):
                    st.dataframe(pd.DataFrame(unverified)[["who", "what", "when", "line", "checks"]],
                                 width="stretch", hide_index=True)
            with st.expander("Your chat, numbered (the lines action items cite)"):
                st.text("\n".join(f"{i:>3}  {s}: {m}" for i, (s, m) in enumerate(res["lines"], 1)))
            if res["examples"]:
                st.markdown("#### Retrieved example conversations (used as style examples)")
                for doc, p in res["examples"]:
                    st.markdown(f"- [{doc['source']}/{doc['split']} #{doc['row']}]({source_link(doc['doc_id'])}) — "
                                f"*{doc['summary']}*")
