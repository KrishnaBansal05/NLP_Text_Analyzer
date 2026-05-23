import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from collections import Counter

from modules.preprocessing import preprocess_text
from modules.keyword_extraction import extract_keywords
from modules.ner import extract_entities
from modules.sentiment import analyze_sentiment
from modules.ngrams import generate_ngrams
from modules.bow import bag_of_words

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NLP Text Analysis System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.sidebar.write("")  # Forces sidebar render

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
  }

  /* Hide default Streamlit header chrome */
  #MainMenu, footer { visibility: hidden; }

  /* Page background */
  .stApp {
    background: #0d0f14;
    color: #e8e6e1;
  }

  /* Hero header */
  .nlp-hero {
    background: linear-gradient(135deg, #1a1d26 0%, #111318 100%);
    border: 1px solid #2a2d3a;
    border-radius: 16px;
    padding: 36px 40px 28px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .nlp-hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(99,179,237,0.12) 0%, transparent 70%);
    border-radius: 50%;
  }
  .nlp-hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: #f0ede8;
    margin: 0 0 8px;
    letter-spacing: -0.5px;
  }
  .nlp-hero p {
    color: #7a8399;
    font-size: 1rem;
    font-weight: 300;
    margin: 0;
  }
  .nlp-hero .accent { color: #63b3ed; }

  /* Sidebar */
  [data-testid="stSidebar"] {
  background: #111318 !important;
  border-right: 2px solid #63b3ed !important;  /* ADD THIS */
  }
  .sidebar-logo {
    font-family: 'DM Serif Display', serif;
    font-size: 1.35rem;
    color: #f0ede8;
    padding: 4px 0 18px;
    border-bottom: 1px solid #1e2130;
    margin-bottom: 20px;
  }
  .sidebar-logo span { color: #63b3ed; }

  /* Cards */
  .result-card {
    background: #13161f;
    border: 1px solid #1e2130;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
  }
  .result-card h4 {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #63b3ed;
    margin: 0 0 10px;
  }
  .result-card p {
    color: #c8c5be;
    font-size: 0.95rem;
    margin: 0;
    line-height: 1.7;
  }

  /* Entity highlight colours */
  .ent-PERSON  { background: rgba(237,137,54,0.18);  color: #f6ad55; border-radius: 4px; padding: 1px 5px; font-weight: 500; }
  .ent-ORG     { background: rgba(99,179,237,0.18);  color: #63b3ed; border-radius: 4px; padding: 1px 5px; font-weight: 500; }
  .ent-GPE     { background: rgba(104,211,145,0.18); color: #68d391; border-radius: 4px; padding: 1px 5px; font-weight: 500; }
  .ent-DATE    { background: rgba(183,148,246,0.18); color: #b794f4; border-radius: 4px; padding: 1px 5px; font-weight: 500; }
  .ent-DEFAULT { background: rgba(160,174,192,0.14); color: #a0aec0; border-radius: 4px; padding: 1px 5px; font-weight: 500; }

  /* Keyword pill */
  .kw-pill {
    display: inline-block;
    background: #1a1d26;
    border: 1px solid #2a2d3a;
    border-radius: 20px;
    padding: 4px 14px;
    margin: 4px;
    font-size: 0.88rem;
    color: #c8c5be;
  }
  .kw-score { color: #63b3ed; font-weight: 600; margin-left: 6px; }

  /* Tab overrides */
  .stTabs [data-baseweb="tab-list"] {
    background: #111318;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #7a8399;
    font-size: 0.88rem;
    padding: 7px 16px;
  }
  .stTabs [aria-selected="true"] {
    background: #1a1d26 !important;
    color: #f0ede8 !important;
  }

  /* Metrics */
  [data-testid="metric-container"] {
    background: #13161f;
    border: 1px solid #1e2130;
    border-radius: 10px;
    padding: 14px 18px;
  }
  [data-testid="metric-container"] label { color: #7a8399; font-size: 0.78rem; }
  [data-testid="metric-container"] [data-testid="metric-value"] { color: #f0ede8; font-size: 1.6rem; }

  /* Divider */
  hr { border-color: #1e2130; }

  /* Scrollable BOW box */
  .bow-box {
    background: #0d0f14;
    border: 1px solid #1e2130;
    border-radius: 8px;
    padding: 14px 18px;
    max-height: 200px;
    overflow-y: auto;
    font-size: 0.82rem;
    color: #7a8399;
    line-height: 1.8;
  }

  /* N-gram row */
  .ngram-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid #1e2130;
    font-size: 0.9rem;
  }
  .ngram-row:last-child { border-bottom: none; }
  .ngram-text { color: #c8c5be; }
  .ngram-count {
    color: #63b3ed;
    font-weight: 600;
    font-size: 0.85rem;
    background: rgba(99,179,237,0.1);
    padding: 2px 10px;
    border-radius: 10px;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🧠 NLP <span>Studio</span></div>', unsafe_allow_html=True)

    input_mode = st.radio("Input Mode", ["✏️ Text Input", "📂 Upload File (.txt)"], label_visibility="collapsed")

    st.markdown("#### Settings")
    top_n_kw = st.slider("Top N Keywords", min_value=3, max_value=15, value=8)
    top_n_ng = st.slider("Top N N-grams", min_value=5, max_value=20, value=10)
    ngram_type = st.selectbox("N-gram Type", ["Unigram (n=1)", "Bigram (n=2)"])
    n_val = 1 if "Unigram" in ngram_type else 2

    st.divider()
    analyze_btn = st.button("🔍 Analyze Text", use_container_width=True, type="primary")

# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="nlp-hero">
  <h1>NLP Text <span class="accent">Analysis</span> System</h1>
  <p>Preprocessing · Keywords · Entities · Sentiment · N-Grams · Bag of Words · Visualizations</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────────
input_text = ""

if "✏️" in input_mode:
    input_text = st.text_area(
        "Enter text to analyse",
        height=180,
        placeholder="Paste or type any paragraph, article, or document here…",
        label_visibility="collapsed",
    )
else:
    uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
    if uploaded:
        input_text = uploaded.read().decode("utf-8", errors="ignore")
        with st.expander("📄 File Preview", expanded=True):
            st.text(input_text[:2000] + ("…" if len(input_text) > 2000 else ""))

st.divider()

# ─────────────────────────────────────────────
# ANALYSIS
# ─────────────────────────────────────────────
if analyze_btn:
    if not input_text.strip():
        st.warning("⚠️  Please provide some text before analysing.")
        st.stop()

    with st.spinner("Running analysis pipeline…"):
        pre   = preprocess_text(input_text)
        kws   = extract_keywords(input_text, top_n_kw)
        ents  = extract_entities(input_text)
        sent_label, sent_scores = analyze_sentiment(input_text)
        ngrams = generate_ngrams(input_text, n_val)
        vocab, vec = bag_of_words(input_text)

    st.success("✅  Analysis complete!")

    # ── TABS ────────────────────────────────
    tabs = st.tabs([
        "🧹 Preprocessing",
        "🔑 Keywords",
        "🧠 Named Entities",
        "😊 Sentiment",
        "🔤 N-Grams",
        "🧮 Bag of Words",
        "📊 Visualization",
    ])

    # ── 1 · PREPROCESSING ───────────────────
    with tabs[0]:
        st.markdown("#### Text Preprocessing Pipeline")
        steps = [
            ("Tokens",            pre.get("tokens", [])),
            ("Lowercase",         pre.get("lowercase", "")),
            ("Stopwords Removed", pre.get("stopwords_removed", [])),
            ("Lemmatized",        pre.get("lemmatized", [])),
        ]
        for label, value in steps:
            with st.expander(f"**{label}**", expanded=False):
                if isinstance(value, list):
                    display = "  ·  ".join(value) if value else "—"
                else:
                    display = str(value) if value else "—"
                st.markdown(f'<div class="result-card"><p>{display}</p></div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        tokens_list = pre.get("tokens", [])
        lemmas_list = pre.get("lemmatized", pre.get("stopwords_removed", []))
        col1.metric("Total Tokens", len(tokens_list))
        col2.metric("After Stopword Removal", len(pre.get("stopwords_removed", [])))
        col3.metric("Unique Lemmas", len(set(lemmas_list)))

    # ── 2 · KEYWORDS ────────────────────────
    with tabs[1]:
        st.markdown("#### Top Keywords by Score")
        if kws:
            sorted_kws = sorted(kws, key=lambda x: x[1], reverse=True)
            col_a, col_b = st.columns([2, 1])
            with col_a:
                pills_html = ""
                for word, score in sorted_kws:
                    pills_html += f'<span class="kw-pill">{word}<span class="kw-score">{score:.3f}</span></span>'
                st.markdown(pills_html, unsafe_allow_html=True)
            with col_b:
                st.dataframe(
                    {"Keyword": [w for w, _ in sorted_kws], "Score": [round(s, 4) for _, s in sorted_kws]},
                    use_container_width=True, hide_index=True
                )
        else:
            st.info("No keywords extracted.")

    # ── 3 · NER ─────────────────────────────
    with tabs[2]:
        st.markdown("#### Named Entity Recognition")
        ENTITY_COLORS = {"PERSON": "ent-PERSON", "ORG": "ent-ORG", "GPE": "ent-GPE", "DATE": "ent-DATE"}

        if ents:
            # Summary table
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(
                    {"Entity": [e for e, _ in ents], "Label": [l for _, l in ents]},
                    use_container_width=True, hide_index=True
                )
            with col2:
                # Highlighted text
                highlighted = input_text
                for entity, label in sorted(ents, key=lambda x: len(x[0]), reverse=True):
                    css_cls = ENTITY_COLORS.get(label, "ent-DEFAULT")
                    highlighted = highlighted.replace(
                        entity,
                        f'<span class="{css_cls}">{entity} <sup style="font-size:0.6rem;">{label}</sup></span>',
                        1,
                    )
                st.markdown(
                    f'<div class="result-card"><p style="line-height:2">{highlighted}</p></div>',
                    unsafe_allow_html=True,
                )
            # Legend
            legend_html = ""
            for lbl, cls in ENTITY_COLORS.items():
                legend_html += f'<span class="{cls}" style="margin-right:10px;">{lbl}</span>'
            st.markdown(legend_html, unsafe_allow_html=True)
        else:
            st.info("No named entities detected.")

    # ── 4 · SENTIMENT ───────────────────────
    with tabs[3]:
        st.markdown("#### Sentiment Analysis")
        EMOJI_MAP = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}
        emoji = EMOJI_MAP.get(sent_label, "🤔")

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(
                f'<div class="result-card"><h4>Sentiment</h4>'
                f'<p style="font-size:2.2rem;margin-bottom:4px;">{emoji}</p>'
                f'<p style="font-size:1.4rem;font-weight:600;color:#f0ede8;">{sent_label}</p></div>',
                unsafe_allow_html=True,
            )
        with col2:
            compound = sent_scores.get("compound", 0) if isinstance(sent_scores, dict) else 0
            normalised = (compound + 1) / 2  # map -1..1 → 0..1
            bar_color = "#68d391" if compound >= 0.05 else ("#fc8181" if compound <= -0.05 else "#f6ad55")
            st.markdown(f"**Compound Score:** `{compound:.4f}`")
            st.progress(normalised)
            st.markdown("**Score Breakdown:**")
            if isinstance(sent_scores, dict):
                score_cols = st.columns(len(sent_scores))
                for i, (k, v) in enumerate(sent_scores.items()):
                    score_cols[i].metric(k.capitalize(), f"{v:.4f}")

    # ── 5 · N-GRAMS ─────────────────────────
    with tabs[4]:
        st.markdown(f"#### {ngram_type} — Top {top_n_ng}")
        if ngrams:
            ngrams_sorted = sorted(ngrams, key=lambda x: x[1], reverse=True)[:top_n_ng]
            html_rows = '<div class="result-card">'
            for gram, count in ngrams_sorted:
                label = " ".join(gram) if isinstance(gram, tuple) else str(gram)
                html_rows += f'<div class="ngram-row"><span class="ngram-text">{label}</span><span class="ngram-count">{count}</span></div>'
            html_rows += "</div>"
            st.markdown(html_rows, unsafe_allow_html=True)
        else:
            st.info("No n-grams generated.")

    # ── 6 · BAG OF WORDS ────────────────────
    with tabs[5]:
        st.markdown("#### Bag of Words Representation")
        col1, col2 = st.columns(2)
        col1.metric("Vocabulary Size", len(vocab))
        col2.metric("Vector Length", len(vec) if hasattr(vec, "__len__") else "—")

        st.markdown("**Vocabulary:**")
        vocab_str = "  ·  ".join(vocab.tolist()) if len(vocab) > 0 else "—"
        st.markdown(f'<div class="bow-box">{vocab_str}</div>', unsafe_allow_html=True)

        st.markdown("**Vector:**")
        vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        vec_str = "  ".join(str(v) for v in vec_list) if len(vec_list) > 0 else "—"
        vec_str = "  ".join(str(v) for v in vec_list)
        st.markdown(f'<div class="bow-box">{vec_str}</div>', unsafe_allow_html=True)

    # ── 7 · VISUALIZATION ───────────────────
    with tabs[6]:
        st.markdown("#### Visual Analytics")

        lemmas = pre.get("lemmatized", pre.get("stopwords_removed", []))
        freq   = Counter(lemmas).most_common(15)

        col1, col2 = st.columns(2)

        # Chart 1 – Word frequency
        with col1:
            st.markdown("**Word Frequency (Lemmatized)**")
            if freq:
                words_f, counts_f = zip(*freq)
                fig1, ax1 = plt.subplots(figsize=(6, 4))
                fig1.patch.set_facecolor("#13161f")
                ax1.set_facecolor("#0d0f14")
                bars = ax1.barh(words_f, counts_f, color="#63b3ed", edgecolor="none")
                ax1.invert_yaxis()
                ax1.set_xlabel("Frequency", color="#7a8399", fontsize=9)
                ax1.set_title("Top Words", color="#f0ede8", fontsize=11, pad=10)
                ax1.tick_params(colors="#c8c5be", labelsize=8)
                for spine in ax1.spines.values():
                    spine.set_visible(False)
                ax1.xaxis.set_tick_params(color="#1e2130")
                ax1.yaxis.set_tick_params(color="#1e2130")
                ax1.grid(axis="x", color="#1e2130", linewidth=0.5)
                st.pyplot(fig1)
                plt.close(fig1)
            else:
                st.info("Not enough data for chart.")

        # Chart 2 – N-gram frequency
        with col2:
            st.markdown(f"**{ngram_type} Frequency**")
            if ngrams:
                ng_data = sorted(ngrams, key=lambda x: x[1], reverse=True)[:12]
                ng_labels = [" ".join(g) if isinstance(g, tuple) else str(g) for g, _ in ng_data]
                ng_counts = [c for _, c in ng_data]
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                fig2.patch.set_facecolor("#13161f")
                ax2.set_facecolor("#0d0f14")
                ax2.barh(ng_labels, ng_counts, color="#b794f4", edgecolor="none")
                ax2.invert_yaxis()
                ax2.set_xlabel("Count", color="#7a8399", fontsize=9)
                ax2.set_title(f"Top {ngram_type}s", color="#f0ede8", fontsize=11, pad=10)
                ax2.tick_params(colors="#c8c5be", labelsize=8)
                for spine in ax2.spines.values():
                    spine.set_visible(False)
                ax2.grid(axis="x", color="#1e2130", linewidth=0.5)
                st.pyplot(fig2)
                plt.close(fig2)
            else:
                st.info("Not enough data for chart.")

else:
    # Idle state
    st.markdown("""
    <div style="text-align:center;padding:60px 20px;color:#3a3f52;">
      <div style="font-size:3.5rem;margin-bottom:16px;">🧠</div>
      <div style="font-family:'DM Serif Display',serif;font-size:1.4rem;color:#4a5068;margin-bottom:10px;">
        Ready to Analyse
      </div>
      <div style="font-size:0.9rem;color:#2e3347;">
        Enter text or upload a file, then click <strong style="color:#3a4a60;">Analyse Text</strong> in the sidebar.
      </div>
    </div>
    """, unsafe_allow_html=True)