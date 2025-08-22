
import os
import sqlite3
import tempfile
import pathlib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="LuxQuant Signals Analyzer", layout="wide")

@st.cache_data(show_spinner=False)
def load_tables(db_path: str):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tbls = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    result = {"__tables__": tbls}

    def safe_read(sql):
        try:
            return pd.read_sql(sql, con)
        except Exception:
            return None

    result["signals"] = safe_read("SELECT * FROM signals")
    for tname in ["signal_updates", "updates", "signal_update_log"]:
        if tname in tbls:
            result["updates"] = safe_read(f"SELECT * FROM {tname}")
            break
    for tname in ["executions", "fills", "signal_fills"]:
        if tname in tbls:
            result["fills"] = safe_read(f"SELECT * FROM {tname}")
            break

    con.close()
    return result

def ensure_datetime(df, col):
    if df is not None and col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def infer_outcome_from_updates(updates: pd.DataFrame) -> pd.DataFrame:
    if updates is None or updates.empty:
        return pd.DataFrame(columns=["signal_id", "final_outcome", "tp_level"])

    upd = updates.copy()
    col_time = "update_at" if "update_at" in upd.columns else ("created_at" if "created_at" in upd.columns else None)
    if col_time is not None:
        upd = ensure_datetime(upd, col_time).sort_values(["signal_id", col_time])
    if "update_type" not in upd.columns:
        for c in ["status", "type", "event"]:
            if c in upd.columns:
                upd["update_type"] = upd[c]
                break
    if "signal_id" not in upd.columns or "update_type" not in upd.columns:
        return pd.DataFrame(columns=["signal_id", "final_outcome", "tp_level"])

    def norm(u):
        if pd.isna(u):
            return None
        s = str(u).lower()
        if "tp4" in s: return "tp4"
        if "tp3" in s: return "tp3"
        if "tp2" in s: return "tp2"
        if "tp1" in s: return "tp1"
        if "sl" in s or "stop" in s: return "sl"
        if "hit" in s and "tp" in s:
            for k in ["4","3","2","1"]:
                if f"tp{k}" in s: return f"tp{k}"
        return s

    upd["update_type_norm"] = upd["update_type"].map(norm)
    rank = {"sl": 0, "tp1": 1, "tp2": 2, "tp3": 3, "tp4": 4}
    upd["rank"] = upd["update_type_norm"].map(rank)

    agg = upd.groupby("signal_id").agg(max_rank=("rank","max"))
    agg["tp_level"] = agg["max_rank"].fillna(-1).astype(int)
    inv_rank = {v:k for k,v in rank.items()}
    agg["final_outcome"] = agg["tp_level"].map(lambda r: inv_rank.get(r, "open"))
    agg = agg.drop(columns=["max_rank"]).reset_index()
    return agg

def compute_planned_rr(signals: pd.DataFrame) -> pd.DataFrame:
    if signals is None or signals.empty:
        return pd.DataFrame()

    need_cols = ["signal_id","pair","entry","stop1","stop2","target1","target2","target3","target4"]
    for c in need_cols:
        if c not in signals.columns:
            signals[c] = np.nan

    df = signals.copy()
    df["stop_used"] = np.where(df["stop1"].notna(), df["stop1"], df["stop2"])
    df["planned_tp"] = np.nan
    for col in ["target4","target3","target2","target1"]:
        df["planned_tp"] = np.where(df[col].notna() & df["planned_tp"].isna(), df[col], df["planned_tp"])

    df["risk_abs"] = (df["entry"] - df["stop_used"]).abs()
    df["planned_reward"] = (df["planned_tp"] - df["entry"]).abs()
    df["rr_planned"] = np.where(df["risk_abs"]>0, df["planned_reward"]/df["risk_abs"], np.nan)
    return df[["signal_id","pair","entry","stop_used","planned_tp","risk_abs","planned_reward","rr_planned"]]

def safe_col(df, candidates, default=None):
    if df is None:
        return default
    for c in candidates:
        if c in df.columns:
            return c
    return default

# ===== Sidebar =====
st.sidebar.title("LuxQuant Analyzer")
db_file = st.sidebar.file_uploader("Upload SQLite DB (.sqlite / .db)", type=["sqlite","db"])
db_path = None
if db_file is not None:
    tmpdir = tempfile.gettempdir()
    db_path = os.path.join(tmpdir, f"uploaded_{db_file.name}")
    with open(db_path, "wb") as f:
        f.write(db_file.getbuffer())
else:
    db_path = st.sidebar.text_input("...atau masukkan path lokal DB", value="cbs_signals.sqlite")

run_btn = st.sidebar.button("Load / Refresh")

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
date_from = st.sidebar.date_input("Start date", value=None)
date_to   = st.sidebar.date_input("End date", value=None)
pair_filter = st.sidebar.text_input("Filter pair (comma-separated, optional)")

# ===== Main =====
st.title("📊 LuxQuant Signals Analyzer")
st.caption("Analisis interaktif: win rate, distribusi TP, RR planned, TP4 rate per pair, dan timeline sinyal.")

if run_btn:
    if not db_path or not os.path.exists(db_path):
        st.error("File DB tidak ditemukan. Upload atau isi path yang benar.")
        st.stop()

    data = load_tables(db_path)
    tables = data.get("__tables__", [])
    st.write("Tables found:", tables)

    df_signals = data.get("signals")
    df_updates = data.get("updates")
    df_fills   = data.get("fills")

    if df_signals is None or df_signals.empty:
        st.error("Tabel 'signals' tidak ditemukan atau kosong. Pastikan DB berisi tabel signals.")
        st.stop()

    created_col = safe_col(df_signals, ["created_at","timestamp","time","ts"])
    pair_col    = safe_col(df_signals, ["pair","symbol","coin"], default="pair")

    if created_col:
        df_signals = ensure_datetime(df_signals, created_col)
    else:
        df_signals["created_at"] = pd.NaT
        created_col = "created_at"

    if pair_col != "pair":
        df_signals.rename(columns={pair_col:"pair"}, inplace=True)

    if date_from:
        df_signals = df_signals[df_signals[created_col] >= pd.to_datetime(date_from)]
    if date_to:
        df_signals = df_signals[df_signals[created_col] < pd.to_datetime(date_to) + pd.Timedelta(days=1)]

    if pair_filter.strip():
        pairs = [p.strip().upper() for p in pair_filter.split(",") if p.strip()]
        df_signals = df_signals[df_signals["pair"].str.upper().isin(pairs)]

    outcomes = infer_outcome_from_updates(df_updates)
    df = df_signals.merge(outcomes, on="signal_id", how="left")

    rr = compute_planned_rr(df_signals)
    df = df.merge(rr, on="signal_id", how="left")

    c1,c2,c3,c4,c5 = st.columns(5)
    total = len(df)
    tp_hits = (df["final_outcome"].fillna("open").str.startswith("tp")).sum()
    sl_hits = (df["final_outcome"]=="sl").sum()
    open_cnt = (df["final_outcome"].isna() | (df["final_outcome"]=="open")).sum()
    winrate = (tp_hits / total * 100) if total else 0.0

    c1.metric("Total Signals", f"{total:,}")
    c2.metric("TP Hits", f"{tp_hits:,}")
    c3.metric("SL Hits", f"{sl_hits:,}")
    c4.metric("Open/Unresolved", f"{open_cnt:,}")
    c5.metric("Winrate", f"{winrate:0.2f}%")

    st.markdown("---")

    st.subheader("Distribusi Outcome (TP level vs SL/Open)")
    dist = df["final_outcome"].fillna("open").value_counts().rename_axis("outcome").reset_index(name="count")
    fig_dist = px.bar(dist, x="outcome", y="count")
    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("TP4 Rate & Planned RR per Pair")
    df["tp_level"] = df["tp_level"].fillna(-1).astype(int)
    by_pair = df.groupby("pair").agg(
        n=("signal_id","count"),
        tp4=("tp_level", lambda s: (s==4).sum()),
        tp_any=("tp_level", lambda s: (s>=1).sum()),
        rr_avg=("rr_planned","mean"),
        rr_med=("rr_planned","median"),
    ).reset_index()
    by_pair["tp4_rate"] = np.where(by_pair["n"]>0, by_pair["tp4"]/by_pair["n"], 0.0)
    by_pair["tp_hit_rate"] = np.where(by_pair["n"]>0, by_pair["tp_any"]/by_pair["n"], 0.0)

    st.dataframe(by_pair.sort_values(["tp4_rate","rr_avg"], ascending=False), use_container_width=True)

    fig_tp4 = px.bar(by_pair.sort_values("tp4_rate", ascending=False).head(30), x="pair", y="tp4_rate")
    st.plotly_chart(fig_tp4, use_container_width=True)

    st.subheader("Timeline Sinyal per Hari")
    if pd.api.types.is_datetime64_any_dtype(df[created_col]):
        daily = df.set_index(created_col).groupby(pd.Grouper(freq="D")).size().reset_index(name="signals")
        fig_daily = px.line(daily, x=created_col, y="signals")
        st.plotly_chart(fig_daily, use_container_width=True)
    else:
        st.info("Kolom tanggal tidak tersedia, timeline dilewati.")

    with st.expander("Lihat Data Mentah (signals + outcomes + RR)"):
        st.dataframe(df, use_container_width=True)

    st.success("Analisis selesai. Gunakan filter di sidebar untuk menyesuaikan tampilan.")
else:
    st.info("Upload/masukkan path DB, lalu klik **Load / Refresh** di sidebar.")
