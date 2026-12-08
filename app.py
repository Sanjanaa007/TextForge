import html
import time

import streamlit as st

from textgen import generate_stream, load_artifacts

st.set_page_config(page_title="NeuralQuill · LSTM Text Generator", page_icon="🧠", layout="wide")

# ---------- styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 10% -10%, rgba(0,229,255,.12), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(168,85,247,.14), transparent 60%),
    #060A13;
}
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1100px; }

.badge {
  display:inline-block; padding:4px 12px; border-radius:999px; font-size:.72rem; letter-spacing:.14em;
  color:#00E5FF; border:1px solid rgba(0,229,255,.4); background:rgba(0,229,255,.08);
  font-family:'JetBrains Mono',monospace;
}
.hero-title {
  font-size:3.2rem; font-weight:700; line-height:1.05; margin:.6rem 0 .3rem;
  background:linear-gradient(90deg,#00E5FF 0%,#7C9CFF 50%,#C084FC 100%);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.hero-sub { color:#8FA3BF; font-size:1.05rem; margin-bottom:1.6rem; }

.panel {
  background:rgba(13,20,36,.72); border:1px solid rgba(124,156,255,.18);
  border-radius:16px; padding:1.1rem 1.3rem; backdrop-filter: blur(10px);
  box-shadow:0 0 40px rgba(0,229,255,.04);
}
.label { color:#7C9CFF; font-size:.72rem; letter-spacing:.16em; text-transform:uppercase;
  font-family:'JetBrains Mono',monospace; margin-bottom:.4rem; }

.output {
  font-family:'JetBrains Mono',monospace; font-size:.95rem; line-height:1.7; color:#D6E4FF;
  white-space:pre-wrap; min-height:200px; padding:1.2rem 1.4rem; border-radius:14px;
  background:linear-gradient(180deg,rgba(6,10,19,.9),rgba(13,20,36,.9));
  border:1px solid rgba(0,229,255,.22); box-shadow:inset 0 0 30px rgba(0,229,255,.05);
}
.cursor { color:#00E5FF; animation: blink 1s steps(1) infinite; }
@keyframes blink { 50% { opacity:0; } }

.stat { text-align:center; padding:.8rem; border-radius:12px;
  background:rgba(13,20,36,.72); border:1px solid rgba(124,156,255,.16); }
.stat b { display:block; font-size:1.5rem; color:#00E5FF; font-family:'JetBrains Mono',monospace; }
.stat span { font-size:.7rem; letter-spacing:.14em; color:#8FA3BF; text-transform:uppercase; }

div.stButton > button {
  width:100%; border:0; border-radius:12px; padding:.8rem 1rem; font-weight:700; font-size:1rem;
  color:#04121A; background:linear-gradient(90deg,#00E5FF,#7C9CFF,#C084FC);
  box-shadow:0 0 24px rgba(0,229,255,.35); transition:all .2s;
}
div.stButton > button:hover { transform:translateY(-1px); box-shadow:0 0 36px rgba(0,229,255,.6); color:#04121A; }
section[data-testid="stSidebar"] { background:#0A101D; border-right:1px solid rgba(124,156,255,.14); }
textarea { font-family:'JetBrains Mono',monospace !important; }
.foot { text-align:center; color:#56677F; font-size:.78rem; margin-top:2.5rem; font-family:'JetBrains Mono',monospace; }
</style>
""", unsafe_allow_html=True)


# ---------- model ----------
@st.cache_resource(show_spinner="Loading neural network...")
def get_model():
    return load_artifacts()


try:
    model, chars = get_model()
except Exception as e:
    st.error(f"Couldn't load model.keras / vocab.json: {e}")
    st.stop()

# ---------- state ----------
PRESETS = {"Calm": 0.4, "Balanced": 0.8, "Wild": 1.2}
st.session_state.setdefault("temp", 0.8)
st.session_state.setdefault("length", 400)
st.session_state.setdefault("topk", 0)
st.session_state.setdefault("result", "")
st.session_state.setdefault("stats", None)


def apply_preset():
    mode = st.session_state.get("mode")
    if mode:
        st.session_state.temp = PRESETS[mode]


# ---------- sidebar ----------
with st.sidebar:
    st.markdown('<div class="label">Control panel</div>', unsafe_allow_html=True)
    st.segmented_control("Creativity mode", list(PRESETS), default="Balanced",
                         key="mode", on_change=apply_preset)
    st.slider("Temperature", 0.1, 1.5, step=0.05, key="temp",
              help="Low = safe and repetitive. High = wild and chaotic.")
    st.slider("Max length (characters)", 50, 1500, step=50, key="length")
    st.slider("Top-k (0 = off)", 0, 50, key="topk",
              help="Only sample from the k most likely characters.")
    st.divider()
    st.markdown('<div class="label">Model</div>', unsafe_allow_html=True)
    st.caption(f"Architecture: 2x LSTM · char-level\n\nParameters: {model.count_params():,}\n\nVocabulary: {len(chars)} chars")

# ---------- hero ----------
st.markdown('<span class="badge">LSTM · CHAR-LEVEL · LIVE INFERENCE</span>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">NeuralQuill</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">A recurrent neural network that writes one character at a time. '
            'Give it a seed, tune the creativity, watch it generate.</div>', unsafe_allow_html=True)

seed_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
with seed_col:
    st.markdown('<div class="label">Seed prompt</div>', unsafe_allow_html=True)
    seed = st.text_area("seed", "ROMEO:\n", height=100, label_visibility="collapsed")
with btn_col:
    go = st.button("⚡ Generate")


def render(text, cursor=False):
    cur = '<span class="cursor">▌</span>' if cursor else ""
    return f'<div class="output">{html.escape(text)}{cur}</div>'


st.markdown('<div class="label" style="margin-top:1rem">Output</div>', unsafe_allow_html=True)
out = st.empty()

if go:
    text, t0, buf = seed, time.time(), 0
    out.markdown(render(text, True), unsafe_allow_html=True)
    for ch in generate_stream(model, chars, seed, st.session_state.length,
                              st.session_state.temp, st.session_state.topk):
        text += ch
        buf += 1
        if buf % 3 == 0:
            out.markdown(render(text, True), unsafe_allow_html=True)
    out.markdown(render(text), unsafe_allow_html=True)
    st.session_state.result = text
    st.session_state.stats = (len(text) - len(seed), len(text.split()),
                              st.session_state.temp, time.time() - t0)
elif st.session_state.result:
    out.markdown(render(st.session_state.result), unsafe_allow_html=True)
else:
    out.markdown(render("Press Generate to begin..."), unsafe_allow_html=True)

if st.session_state.stats:
    n, w, t, secs = st.session_state.stats
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lab in [(c1, f"{n}", "Chars generated"), (c2, f"{w}", "Words"),
                          (c3, f"{t:.2f}", "Temperature"), (c4, f"{secs:.1f}s", "Time")]:
        col.markdown(f'<div class="stat"><b>{val}</b><span>{lab}</span></div>', unsafe_allow_html=True)
    st.download_button("⬇ Download text", st.session_state.result, "generated.txt")

st.markdown('<div class="foot">Built with TensorFlow · Keras · Streamlit</div>', unsafe_allow_html=True)
