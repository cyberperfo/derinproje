"""
AMC-Defense-DL — Streamlit canlı demo (Adım 4).

Çalıştırma (proje kökünden):
    streamlit run src/app.py

Sekmeler:
    1) Canlı Sınıflandırma : modülasyon / SNR / kanal seç -> sinyal üret -> tahmin, olasılıklar,
                             I/Q zaman serisi, takımyıldız, spektrum, dikkat ağırlıkları
    2) Model Karşılaştırma : aynı çerçeve üzerinde tüm checkpoint'lerin tahmini
    3) SNR Taraması        : seçili modülasyon için -20…+18 dB canlı doğruluk eğrisi
Kendi I/Q kaydınızı da .npy olarak (2,128) veya (N,2,128) yükleyebilirsiniz.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run src/app.py` yalnızca src/ dizinini ekler
    sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.inference import (
    CHECKPOINT_DIR, classify, list_checkpoints, load_model, simulate_frame, snr_sweep, spectrum_db,
)
from src.signal_generator import MODULATIONS, SNRS, ChannelConfig

BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#9aa4b2"
MODEL_COLORS = {"cnn_bilstm_attn": BLUE, "cnn1d": ORANGE}

st.set_page_config(page_title="AMC-Defense-DL Canlı Demo", page_icon="📡", layout="wide")


# --------------------------------------------------------------------------- #
# Model yükleme (önbellekli)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Model yükleniyor...")
def get_model(path: str, mtime: float):
    return load_model(path)


def available_models():
    out = {}
    for p in list_checkpoints():
        try:
            out[p.stem] = get_model(str(p), p.stat().st_mtime)
        except Exception as e:  # bozuk / uyumsuz checkpoint demoyu düşürmesin
            st.sidebar.warning(f"{p.name} yüklenemedi: {e}")
    # Ana model önce
    return dict(sorted(out.items(), key=lambda kv: kv[0] != "cnn_bilstm_attn"))


models = available_models()

st.title("📡 AMC-Defense-DL — Otomatik Modülasyon Sınıflandırması")
st.caption("1D-CNN + BiLSTM + Self-Attention · düşük SNR, Rayleigh/Rician sönümleme ve karıştırma altında 11 sınıf")

if not models:
    st.error(
        f"`{CHECKPOINT_DIR.relative_to(ROOT)}` içinde checkpoint bulunamadı.\n\n"
        "Önce Adım 3'teki eğitimi çalıştırın (`python -m src.train --model cnn_bilstm_attn`) "
        "ya da önceki oturumdan indirdiğiniz `sonuclar.zip` dosyasını proje köküne açın."
    )
    st.stop()

# --------------------------------------------------------------------------- #
# Kenar çubuğu: sinyal ve kanal ayarları
# --------------------------------------------------------------------------- #
sb = st.sidebar
sb.header("Model")
model_key = sb.selectbox("Sınıflandırıcı", list(models), format_func=lambda k: models[k].name)
lm = models[model_key]
m = lm.meta
sb.caption(f"{m.get('n_params') or 0:,} parametre · test doğruluğu "
           f"{(m.get('test_acc') or 0) * 100:.1f}% · cihaz {lm.device.type.upper()}")

sb.header("Sinyal kaynağı")
source = sb.radio("Kaynak", ["Simülasyon", "Dosya yükle (.npy)"], horizontal=True, label_visibility="collapsed")

train_ch = (m.get("data_config") or {}).get("channel", {})
sb.header("Kanal")
fading = sb.selectbox("Sönümleme", ["none", "rayleigh", "rician"],
                      index=["none", "rayleigh", "rician"].index(train_ch.get("fading", "rayleigh")),
                      format_func={"none": "Yok (yalnız AWGN)", "rayleigh": "Rayleigh", "rician": "Rician"}.get)
jammer = sb.selectbox("Karıştırıcı (jammer)", ["none", "tone", "noise"],
                      format_func={"none": "Yok", "tone": "Ton", "noise": "Dar bant gürültü"}.get)
jsr = sb.slider("JSR (dB)", -20.0, 10.0, -10.0, 1.0, disabled=jammer == "none")
cfo = sb.slider("Maks. CFO (×10⁻³, normalize)", 0.0, 5.0, 1.0, 0.5)
channel = ChannelConfig(fading=fading, jammer=jammer, jsr_db=jsr, max_cfo=cfo * 1e-3)

_tr_jam, _tr_lo = train_ch.get("jammer", "none"), train_ch.get("jsr_db", -10.0)
_tr_hi = train_ch.get("jsr_db_max") if train_ch.get("jsr_db_max") is not None else _tr_lo
jam_seen = jammer == "none" or (_tr_jam in (jammer, "mixed") and _tr_lo <= jsr <= _tr_hi)
if fading != train_ch.get("fading", fading) or not jam_seen:
    sb.info("Bu kanal ayarı eğitimde görülmedi → genelleme (dağılım dışı) testi.")

# --------------------------------------------------------------------------- #
# Çerçeveyi elde et
# --------------------------------------------------------------------------- #
true_label = None
if source == "Simülasyon":
    sb.header("Sinyal")
    mod = sb.selectbox("Modülasyon (gerçek sınıf)", MODULATIONS, index=MODULATIONS.index("QPSK"))
    snr = sb.select_slider("SNR (dB)", options=list(SNRS), value=10)
    if "seed" not in st.session_state:
        st.session_state.seed = 0
    if sb.button("🎲 Yeni sinyal üret", type="primary"):
        st.session_state.seed += 1
    X = simulate_frame(mod, snr, channel, seed=st.session_state.seed)[0]
    true_label = mod
else:
    up = sb.file_uploader("I/Q dizisi: (2,128) veya (N,2,128) float", type=["npy"])
    if up is None:
        st.info("Kenar çubuğundan bir `.npy` dosyası yükleyin.")
        st.stop()
    arr = np.load(up, allow_pickle=False).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[1] != 2:
        st.error(f"Beklenen biçim (2, L) veya (N, 2, L); gelen {arr.shape}")
        st.stop()
    idx = sb.number_input("Çerçeve no", 0, len(arr) - 1, 0) if len(arr) > 1 else 0
    X = arr[int(idx)]
    snr = None


# --------------------------------------------------------------------------- #
# Grafik yardımcıları
# --------------------------------------------------------------------------- #
def prob_chart(probs, classes, highlight=None, color=BLUE):
    order = np.argsort(probs)
    cols = [GREEN if classes[i] == highlight else color for i in order]
    fig = go.Figure(go.Bar(x=probs[order] * 100, y=[classes[i] for i in order], orientation="h",
                           marker_color=cols, text=[f"{p * 100:.1f}%" for p in probs[order]],
                           textposition="outside", hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=10, r=30, t=10, b=10), xaxis=dict(range=[0, 115], title="Olasılık (%)"))
    return fig


def signal_figure(x, attention=None):
    L = x.shape[1]
    t = np.arange(L)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06,
                        subplot_titles=("I/Q zaman serisi", "Dikkat ağırlıkları a_t (karara katkı)"
                                        if attention is not None else "Anlık genlik |x[t]|"))
    fig.add_trace(go.Scatter(x=t, y=x[0], name="I", line=dict(color=BLUE, width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=x[1], name="Q", line=dict(color=ORANGE, width=1.5)), 1, 1)
    if attention is not None:
        step = L / len(attention)  # CNN'deki MaxPool nedeniyle T = L/2
        fig.add_trace(go.Bar(x=np.arange(len(attention)) * step + step / 2, y=attention, width=step * 0.9,
                             marker_color=GREEN, name="dikkat", showlegend=False), 2, 1)
    else:
        fig.add_trace(go.Scatter(x=t, y=np.hypot(x[0], x[1]), line=dict(color=GREY), showlegend=False), 2, 1)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
    fig.update_xaxes(title_text="örnek", row=2, col=1)
    return fig


def constellation_figure(x):
    lim = float(np.abs(x).max()) * 1.1 + 1e-6
    fig = go.Figure(go.Scatter(x=x[0], y=x[1], mode="markers+lines",
                               line=dict(color="rgba(37,125,224,0.15)", width=1),
                               marker=dict(size=6, color=np.arange(x.shape[1]), colorscale="Blues", showscale=False)))
    fig.update_layout(title="Takımyıldız (I-Q düzlemi)", height=340, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(title="I", range=[-lim, lim], zeroline=True),
                      yaxis=dict(title="Q", range=[-lim, lim], scaleanchor="x", zeroline=True))
    return fig


def spectrum_figure(x):
    f, p = spectrum_db(x)
    fig = go.Figure(go.Scatter(x=f, y=p, line=dict(color=BLUE), fill="tozeroy", fillcolor="rgba(37,125,224,0.12)"))
    fig.update_layout(title="Güç spektrumu", height=340, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title="normalize frekans (f / fs)", yaxis=dict(title="dB", range=[-60, 3]))
    return fig


# --------------------------------------------------------------------------- #
# Sekmeler
# --------------------------------------------------------------------------- #
tab_live, tab_cmp, tab_sweep = st.tabs(["🎯 Canlı Sınıflandırma", "⚖️ Model Karşılaştırma", "📈 SNR Taraması"])

with tab_live:
    pred = classify(lm, X)[0]
    pred_label = lm.classes[pred.pred]
    conf = float(pred.probs[pred.pred])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tahmin", pred_label)
    c2.metric("Güven", f"{conf * 100:.1f}%")
    c3.metric("Gerçek sınıf", true_label or "—")
    c4.metric("Gecikme", f"{pred.latency_ms:.2f} ms")
    if true_label is not None:
        if pred_label == true_label:
            st.success(f"✅ Doğru sınıflandırma ({snr} dB)")
        else:
            st.error(f"❌ Yanlış: {true_label} → {pred_label} ({snr} dB). Düşük SNR'de veya benzer "
                     "takımyıldızlarda (QAM16/QAM64, 8PSK/QPSK, AM-DSB/WBFM) beklenen bir karışıklık.")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(signal_figure(X, pred.attention))
    with right:
        st.markdown("**Sınıf olasılıkları (softmax)**")
        st.plotly_chart(prob_chart(pred.probs, lm.classes, true_label, MODEL_COLORS.get(m.get("model_name"), BLUE)))
    a, b = st.columns(2)
    a.plotly_chart(constellation_figure(X))
    b.plotly_chart(spectrum_figure(X))
    if pred.attention is None:
        st.caption("Seçili model (1D-CNN) dikkat mekanizması içermez; alt panelde anlık genlik gösteriliyor.")

with tab_cmp:
    st.markdown("Aynı I/Q çerçevesi, yüklü tüm modellere verilir.")
    keys = list(models)
    cols = st.columns(len(keys))
    for col, k in zip(cols, keys):
        p = classify(models[k], X)[0]
        lab = models[k].classes[p.pred]
        ok = "" if true_label is None else (" ✅" if lab == true_label else " ❌")
        col.subheader(models[k].name)
        col.metric("Tahmin", f"{lab}{ok}", f"{p.probs[p.pred] * 100:.1f}% güven", delta_color="off")
        col.caption(f"{models[k].meta.get('n_params') or 0:,} parametre · {p.latency_ms:.2f} ms")
        col.plotly_chart(prob_chart(p.probs, models[k].classes, true_label,
                                    MODEL_COLORS.get(models[k].meta.get("model_name"), BLUE)),
                         key=f"cmp_{k}")

with tab_sweep:
    st.markdown("Seçili modülasyon için her SNR seviyesinde yeni çerçeveler üretilir ve modellerin "
                "**canlı doğruluğu** ölçülür (kenar çubuğundaki kanal ayarlarıyla).")
    s1, s2 = st.columns(2)
    sweep_mod = s1.selectbox("Modülasyon", MODULATIONS, index=MODULATIONS.index(true_label or "QPSK"), key="sweep_mod")
    n_per = s2.slider("SNR başına çerçeve", 20, 500, 100, 20)
    if st.button("▶️ Taramayı başlat", type="primary"):
        fig = go.Figure()
        prog = st.progress(0.0)
        for i, k in enumerate(models):
            res = snr_sweep(models[k], sweep_mod, SNRS, channel, n_per_snr=n_per, seed=1000)
            fig.add_trace(go.Scatter(x=list(res), y=[v * 100 for v in res.values()], mode="lines+markers",
                                     name=models[k].name,
                                     line=dict(color=MODEL_COLORS.get(models[k].meta.get("model_name"), GREY), width=2)))
            prog.progress((i + 1) / len(models))
        prog.empty()
        fig.add_hline(y=100 / len(MODULATIONS), line_dash="dot", line_color=GREY,
                      annotation_text="şans seviyesi (%9.1)", annotation_position="bottom right")
        fig.update_layout(height=430, xaxis_title="SNR (dB)", yaxis=dict(title="Doğruluk (%)", range=[0, 105]),
                          title=f"{sweep_mod} — SNR'ye göre doğruluk", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig)
