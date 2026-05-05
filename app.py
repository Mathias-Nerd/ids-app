import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import time
import sqlite3
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IDS Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# THEME TOGGLE
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    dark_mode = st.toggle("🌙 Dark Mode", value=False)
    st.markdown("---")
    st.markdown("### 🛡️ IDS Monitor")
    st.caption("Machine Learning-Based\nIntrusion Detection System")

# ─────────────────────────────────────────────
# THEME CSS
# ─────────────────────────────────────────────
if dark_mode:
    BG       = "#0a0c10"
    SURFACE  = "#161b22"
    BORDER   = "#30363d"
    TEXT     = "#e6edf3"
    MUTED    = "#8b949e"
    GREEN    = "#3fb950"
    RED      = "#f85149"
    BLUE     = "#58a6ff"
    LOG_BG   = "#0d1117"
    LOG_TEXT = "#c9d1d9"
else:
    BG       = "#f6f8fa"
    SURFACE  = "#ffffff"
    BORDER   = "#d0d7de"
    TEXT     = "#1f2328"
    MUTED    = "#656d76"
    GREEN    = "#1a7f37"
    RED      = "#cf222e"
    BLUE     = "#0969da"
    LOG_BG   = "#f6f8fa"
    LOG_TEXT = "#1f2328"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{
    background-color: {BG} !important;
    color: {TEXT} !important;
    font-family: 'DM Sans', sans-serif;
}}
section[data-testid="stSidebar"] {{
    background: {SURFACE} !important;
    border-right: 1px solid {BORDER};
}}
h1, h2, h3, h4 {{
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    color: {TEXT};
}}
.stTabs [data-baseweb="tab-list"] {{
    background: {SURFACE};
    border-radius: 8px;
    border: 1px solid {BORDER};
    padding: 4px;
    gap: 4px;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent;
    border-radius: 6px;
    color: {MUTED};
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    padding: 8px 20px;
}}
.stTabs [aria-selected="true"] {{
    background: {BLUE} !important;
    color: white !important;
}}
.log-box {{
    background: {LOG_BG};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 14px 18px;
    height: 400px;
    overflow-y: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    line-height: 1.75;
}}
.log-benign {{ color: {GREEN}; }}
.log-attack {{ color: {RED}; font-weight: 600; }}
.log-info   {{ color: {BLUE}; }}
.log-warn   {{ color: #e3b341; }}
.stat-wrap {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 14px;
    margin: 16px 0;
}}
.stat-card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 20px;
    text-align: center;
}}
.stat-num {{ font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:700; margin:0; }}
.stat-lbl {{ font-size:0.78rem; color:{MUTED}; text-transform:uppercase; letter-spacing:1px; margin-top:4px; }}
.c-blue   {{ color:{BLUE}; border-top: 3px solid {BLUE}; }}
.c-red    {{ color:{RED};  border-top: 3px solid {RED};  }}
.c-green  {{ color:{GREEN};border-top: 3px solid {GREEN};}}
.info-bar {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 10px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: {MUTED};
    margin-bottom: 16px;
}}
.log-box::-webkit-scrollbar {{ width: 5px; }}
.log-box::-webkit-scrollbar-track {{ background: transparent; }}
.log-box::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 3px; }}
[data-testid="stFileUploader"] {{
    background: {SURFACE};
    border: 1.5px dashed {BORDER};
    border-radius: 8px;
}}
.stDownloadButton > button {{
    background: {GREEN} !important;
    color: white !important;
    border: none !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
    width: 100%;
}}
#MainMenu, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(f"""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
  <span style="font-size:2rem;">🛡️</span>
  <div>
    <h1 style="margin:0;font-size:1.8rem;">Intrusion Detection System</h1>
    <p style="margin:0;color:{MUTED};font-size:0.85rem;font-family:'JetBrains Mono',monospace;">
      ML-powered · CSE-CIC-IDS2018 · Random Forest
    </p>
  </div>
</div>
<hr style="border-color:{BORDER};margin:10px 0 20px 0;">
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DB_PATH   = os.path.join(BASE, "ids_log.db")

# ─────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model    = pickle.load(open(os.path.join(MODEL_DIR, "rf_model.pkl"), "rb"))
    scaler   = pickle.load(open(os.path.join(MODEL_DIR, "scaler.pkl"),   "rb"))
    features = pickle.load(open(os.path.join(MODEL_DIR, "features.pkl"), "rb"))
    return model, scaler, features

model, scaler, features = load_artifacts()

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS scan_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_ts TEXT, filename TEXT,
        total INTEGER, attacks INTEGER, benign INTEGER
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS flow_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER, row_index INTEGER,
        prediction TEXT, ts TEXT
    )""")
    conn.commit(); conn.close()

def log_session(filename, total, attacks, benign):
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.execute(
        "INSERT INTO scan_sessions (session_ts,filename,total,attacks,benign) VALUES (?,?,?,?,?)",
        (datetime.now().isoformat(), filename, total, attacks, benign)
    )
    sid = cur.lastrowid; conn.commit(); conn.close()
    return sid

def log_flows(session_id, preds):
    conn = sqlite3.connect(DB_PATH)
    ts   = datetime.now().isoformat()
    conn.executemany(
        "INSERT INTO flow_logs (session_id,row_index,prediction,ts) VALUES (?,?,?,?)",
        [(session_id, int(i), ("ATTACK" if p==1 else "BENIGN"), ts) for i,p in enumerate(preds)]
    )
    conn.commit(); conn.close()

def get_sessions():
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql_query(
        "SELECT id,session_ts,filename,total,attacks,benign FROM scan_sessions ORDER BY id DESC",
        conn); conn.close()
    return df

def get_flows(session_id=None):
    conn = sqlite3.connect(DB_PATH)
    if session_id:
        df = pd.read_sql_query(
            "SELECT fl.id, fl.session_id, ss.filename, fl.row_index, fl.prediction, fl.ts "
            "FROM flow_logs fl JOIN scan_sessions ss ON fl.session_id=ss.id "
            "WHERE fl.session_id=? ORDER BY fl.row_index",
            conn, params=(session_id,))
    else:
        df = pd.read_sql_query(
            "SELECT fl.id, fl.session_id, ss.filename, fl.row_index, fl.prediction, fl.ts "
            "FROM flow_logs fl JOIN scan_sessions ss ON fl.session_id=ss.id "
            "ORDER BY fl.id DESC LIMIT 2000",
            conn)
    conn.close()
    return df

def clear_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM flow_logs")
    conn.execute("DELETE FROM scan_sessions")
    conn.commit(); conn.close()

init_db()

# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
RAW_RENAME = {
    "dst port":"dst_port","protocol":"protocol","flow duration":"flow_duration",
    "tot fwd pkts":"tot_fwd_pkts","tot bwd pkts":"tot_bwd_pkts",
    "totlen fwd pkts":"totlen_fwd_pkts","totlen bwd pkts":"totlen_bwd_pkts",
    "fwd pkt len max":"fwd_pkt_len_max","fwd pkt len min":"fwd_pkt_len_min",
    "fwd pkt len mean":"fwd_pkt_len_mean","fwd pkt len std":"fwd_pkt_len_std",
    "bwd pkt len max":"bwd_pkt_len_max","bwd pkt len min":"bwd_pkt_len_min",
    "bwd pkt len mean":"bwd_pkt_len_mean","bwd pkt len std":"bwd_pkt_len_std",
    "flow byts/s":"flow_byts/s","flow pkts/s":"flow_pkts/s",
    "flow iat mean":"flow_iat_mean","flow iat std":"flow_iat_std",
    "flow iat max":"flow_iat_max","flow iat min":"flow_iat_min",
    "fwd iat tot":"fwd_iat_tot","fwd iat mean":"fwd_iat_mean",
    "fwd iat std":"fwd_iat_std","fwd iat max":"fwd_iat_max","fwd iat min":"fwd_iat_min",
    "bwd iat tot":"bwd_iat_tot","bwd iat mean":"bwd_iat_mean",
    "bwd iat std":"bwd_iat_std","bwd iat max":"bwd_iat_max","bwd iat min":"bwd_iat_min",
    "fwd psh flags":"fwd_psh_flags","bwd psh flags":"bwd_psh_flags",
    "fwd urg flags":"fwd_urg_flags","bwd urg flags":"bwd_urg_flags",
    "fwd header len":"fwd_header_len","bwd header len":"bwd_header_len",
    "fwd pkts/s":"fwd_pkts/s","bwd pkts/s":"bwd_pkts/s",
    "pkt len min":"pkt_len_min","pkt len max":"pkt_len_max",
    "pkt len mean":"pkt_len_mean","pkt len std":"pkt_len_std","pkt len var":"pkt_len_var",
    "fin flag cnt":"fin_flag_cnt","syn flag cnt":"syn_flag_cnt","rst flag cnt":"rst_flag_cnt",
    "psh flag cnt":"psh_flag_cnt","ack flag cnt":"ack_flag_cnt","urg flag cnt":"urg_flag_cnt",
    "cwe flag count":"cwe_flag_count","ece flag cnt":"ece_flag_cnt",
    "down/up ratio":"down/up_ratio","pkt size avg":"pkt_size_avg",
    "fwd seg size avg":"fwd_seg_size_avg","bwd seg size avg":"bwd_seg_size_avg",
    "fwd byts/b avg":"fwd_byts/b_avg","fwd pkts/b avg":"fwd_pkts/b_avg",
    "fwd blk rate avg":"fwd_blk_rate_avg","bwd byts/b avg":"bwd_byts/b_avg",
    "bwd pkts/b avg":"bwd_pkts/b_avg","bwd blk rate avg":"bwd_blk_rate_avg",
    "subflow fwd pkts":"subflow_fwd_pkts","subflow fwd byts":"subflow_fwd_byts",
    "subflow bwd pkts":"subflow_bwd_pkts","subflow bwd byts":"subflow_bwd_byts",
    "init fwd win byts":"init_fwd_win_byts","init bwd win byts":"init_bwd_win_byts",
    "fwd act data pkts":"fwd_act_data_pkts","fwd seg size min":"fwd_seg_size_min",
    "active mean":"active_mean","active std":"active_std",
    "active max":"active_max","active min":"active_min",
    "idle mean":"idle_mean","idle std":"idle_std","idle max":"idle_max","idle min":"idle_min",
    "label":"label",
}

def safe_log(s): return np.log1p(s.clip(lower=0))

def is_preprocessed(df):
    log_feats = [f for f in features if f.endswith("_log")]
    return sum(1 for c in log_feats if c in df.columns) >= len(log_feats) * 0.7

def run_pipeline(df, already_processed):
    if not already_processed:
        df.columns = df.columns.str.strip().str.lower()
        df = df.rename(columns=RAW_RENAME)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    if not already_processed:
        for feat in features:
            if feat.endswith("_log"):
                base = feat[:-4]
                df[feat] = safe_log(df[base]) if base in df.columns else 0
        act = ["active_mean","active_std","active_max","active_min"]
        present = [c for c in act if c in df.columns]
        df["total_activity"] = df[present].sum(axis=1) if present else 0
    for f in features:
        if f not in df.columns:
            df[f] = 0
    return df[features]

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍  Scan Traffic", "🗄️  Database History"])

# ══════════════════════════════════════════════
# TAB 1 — SCAN
# ══════════════════════════════════════════════
with tab1:
    file = st.file_uploader("Upload CSV — raw or preprocessed network traffic", type=["csv"])

    if file:
        df_upload = pd.read_csv(file)
        already_processed = is_preprocessed(df_upload)
        mode_lbl = "Preprocessed" if already_processed else "Raw · feature engineering will run"

        st.markdown(f"""
        <div class="info-bar">
            📂 <b>{file.name}</b> &nbsp;|&nbsp;
            {df_upload.shape[0]:,} rows · {df_upload.shape[1]} cols &nbsp;|&nbsp;
            <span style="color:{BLUE};">{mode_lbl}</span>
        </div>""", unsafe_allow_html=True)

        with st.spinner("Preparing features..."):
            X        = run_pipeline(df_upload.copy(), already_processed)
            X_scaled = scaler.transform(X)
            preds    = model.predict(X_scaled)

        total   = len(preds)
        attacks = int(np.sum(preds == 1))
        benign  = total - attacks

        st.markdown("<h3 style='margin-bottom:8px;'>📡 Live Traffic Monitor</h3>", unsafe_allow_html=True)
        log_ph = st.empty()
        prog   = st.progress(0)

        BATCH   = max(1, total // 200)
        MAX_VIS = 80
        log_lines = []
        ts0 = datetime.now().strftime("%H:%M:%S")
        log_lines.append(f'<div class="log-info">[{ts0}] ── Scan started · {total:,} flows ──</div>')

        for i in range(0, total, BATCH):
            end   = min(i + BATCH, total)
            chunk = preds[i:end]
            for j, p in enumerate(chunk):
                idx = i + j
                ts  = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                if p == 1:
                    log_lines.append(
                        f'<div class="log-attack">[{ts}]  FLOW #{idx+1:06d}  ──  🚨 ATTACK DETECTED</div>')
                else:
                    log_lines.append(
                        f'<div class="log-benign">[{ts}]  FLOW #{idx+1:06d}  ──  ✅ Normal</div>')

            vis = log_lines[-MAX_VIS:]
            log_ph.markdown(f'<div class="log-box">{"".join(vis)}</div>', unsafe_allow_html=True)
            prog.progress(end / total)
            time.sleep(0.015)

        ts_end = datetime.now().strftime("%H:%M:%S")
        log_lines.append(
            f'<div class="log-warn">[{ts_end}] ── Scan complete · {attacks} attack(s) found ──</div>')
        vis = log_lines[-MAX_VIS:]
        log_ph.markdown(f'<div class="log-box">{"".join(vis)}</div>', unsafe_allow_html=True)
        prog.progress(1.0)

        sid = log_session(file.name, total, attacks, benign)
        log_flows(sid, preds)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h3>📊 Scan Summary</h3>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="stat-wrap">
          <div class="stat-card c-blue">
            <p class="stat-num">{total:,}</p>
            <p class="stat-lbl">Total Flows</p>
          </div>
          <div class="stat-card c-red">
            <p class="stat-num">{attacks:,}</p>
            <p class="stat-lbl">Attacks Detected</p>
          </div>
          <div class="stat-card c-green">
            <p class="stat-num">{benign:,}</p>
            <p class="stat-lbl">Normal Flows</p>
          </div>
        </div>
        """, unsafe_allow_html=True)

        dist_df = pd.DataFrame({"Count": [benign, attacks]}, index=["Benign", "Attack"])
        st.bar_chart(dist_df)

        df_result = df_upload.copy()
        df_result["Prediction"] = np.where(preds == 1, "ATTACK", "BENIGN")
        csv_out = df_result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Full Results CSV",
            csv_out,
            f"ids_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
            use_container_width=True,
        )

# ══════════════════════════════════════════════
# TAB 2 — DATABASE HISTORY
# ══════════════════════════════════════════════
with tab2:
    st.markdown("<h3>🗄️ Scan Session History</h3>", unsafe_allow_html=True)
    sessions = get_sessions()

    if sessions.empty:
        st.info("No scan sessions recorded yet. Run a scan in the Scan Traffic tab first.")
    else:
        display_sess = sessions.copy()
        display_sess.columns = ["ID", "Timestamp", "Filename", "Total", "Attacks", "Benign"]
        display_sess["Attack Rate"] = (
            display_sess["Attacks"] / display_sess["Total"] * 100
        ).round(1).astype(str) + "%"
        st.dataframe(display_sess, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("<h3>📋 Flow-Level Logs</h3>", unsafe_allow_html=True)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            session_options = ["All sessions (last 2000 flows)"] + [
                f"Session {row['ID']} — {row['Filename']} ({row['Timestamp'][:16]})"
                for _, row in display_sess.iterrows()
            ]
            selected = st.selectbox("Filter by session", session_options)

        with col_b:
            filter_pred = st.selectbox("Filter by prediction", ["All", "ATTACK", "BENIGN"])

        if selected == "All sessions (last 2000 flows)":
            flows = get_flows()
        else:
            sid_val = int(selected.split("Session ")[1].split(" ")[0])
            flows   = get_flows(sid_val)

        if filter_pred != "All":
            flows = flows[flows["prediction"] == filter_pred]

        if flows.empty:
            st.info("No flow records found for this filter.")
        else:
            flows.columns = ["ID", "Session ID", "Filename", "Flow #", "Prediction", "Timestamp"]

            def colour_pred(val):
                if val == "ATTACK":
                    return f"color: {RED}; font-weight: bold;"
                return f"color: {GREEN};"

            st.dataframe(
                flows.style.map(colour_pred, subset=["Prediction"]),
                use_container_width=True,
                hide_index=True,
            )

            csv_flows = flows.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export Filtered Logs CSV",
                csv_flows,
                "ids_flow_logs.csv",
                "text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        if st.button("🗑️ Clear All Database Records", type="secondary", use_container_width=True):
            clear_db()
            st.success("Database cleared. Refresh the page.")