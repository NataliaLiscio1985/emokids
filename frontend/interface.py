import os
import sys
import streamlit as st
import pandas as pd
from datetime import datetime
from typing import Dict, Optional, List
from pathlib import Path
import math
from pathlib import Path
import numpy as np
import librosa, librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def _init_state():
    import streamlit as st
    st.session_state.setdefault("analysis_results", {})
    st.session_state.setdefault("informes_generados", {})
    st.session_state.setdefault("datos_personales", {})


def main():
    _init_state()

# === RECS (sin utils) ===
def _build_recommendations_text(results: dict, info: dict, metrics: dict) -> str:
    nombre = info.get("nombre") or "Participante"
    edad = info.get("edad") or "—"
    rol = info.get("rol") or info.get("rol_usuario") or "—"
    dx = info.get("diagnostico") or "—"
    ctx = info.get("contexto") or info.get("contexto_video") or "—"

    frames = metrics.get("frames", 0)
    emociones = metrics.get("emociones_detectadas", 0)
    conf = metrics.get("confianza_promedio", "0%")
    dist = metrics.get("distribucion_emociones", {}) or {}

    # 1) Recs del pipeline si existen
    recs = []
    for k in ("recomendaciones", "recs", "sugerencias"):
        v = results.get(k)
        if isinstance(v, (list, tuple)) and v:
            recs = [str(x).strip() for x in v if str(x).strip()]
            break

    # 2) Heurística si no hay recs
    if not recs:
        def porc(lbl):
            val = dist.get(lbl, "—")
            return float(val.split("%")[0]) if isinstance(val, str) and "%" in val else 0.0
        recs = [
            "Sesiones breves y estructuradas (5–10 min) con refuerzo positivo inmediato.",
            "Apoyos visuales para etiquetar emociones (pictogramas/termómetro emocional).",
            "Registrar 1–2 momentos del día y revisar evolución semanal."
        ]
        if porc("Happy") < 20:  recs.append("Sumar 10–15 min/día de actividades placenteras guiadas.")
        if porc("Sad") >= 20:   recs.append("Rutina ‘veo-siento-necesito’ al final del día.")
        if porc("Angry") >= 15: recs.append("Respiración 4-4-6 y pausa sensorial 30–60s ante frustración.")

    dist_lines = "\n".join([f"{k}: {v}" for k, v in dist.items()]) if dist else "—"
    rec_lines = "\n".join([f"• {r}" for r in recs]) if recs else "• (sin sugerencias automáticas)"

    return (
        "REPORTE DE RECOMENDACIONES PERSONALIZADAS\n"
        "----------------------------------------\n\n"
        f"Participante: {nombre}\n"
        f"Edad: {edad}\n"
        f"Rol: {rol}\n"
        f"Diagnóstico: {dx}\n"
        f"Contexto: {ctx}\n\n"
        "RESUMEN DE RESULTADOS\n"
        f"- Frames analizados: {frames}\n"
        f"- Emociones detectadas: {emociones}\n"
        f"- Confianza promedio: {conf}\n\n"
        "DISTRIBUCIÓN DE EMOCIONES\n"
        f"{dist_lines}\n\n"
        "RECOMENDACIONES\n"
        f"{rec_lines}\n"
    )
# === /RECS ===


# === PATCH: helper para métricas del correo (no toca la UI) ===
def _build_email_metrics(results: dict) -> dict:
    res = results or {}
    frames_list = res.get("emociones", [])  # lista de frames con {'emociones': [...]}
    total_frames = len(frames_list)

    # Mapa de normalización -> clave canónica
    EMO_MAP = {
        # EN
        "happy": "Happy", "happiness": "Happy", "joy": "Happy",
        "neutral": "Neutral",
        "fear": "Fear", "scared": "Fear",
        "surprise": "Surprise", "surprised": "Surprise",
        "sad": "Sad", "sadness": "Sad",
        "angry": "Angry", "anger": "Angry", "mad": "Angry",
        "disgust": "Disgust", "disgusted": "Disgust",
        # ES
        "alegria": "Happy", "alegría": "Happy",
        "neutralidad": "Neutral", "neutro": "Neutral",
        "miedo": "Fear",
        "sorpresa": "Surprise",
        "triste": "Sad", "tristeza": "Sad",
        "enojo": "Angry", "enojado": "Angry", "ira": "Angry",
        "asco": "Disgust",
    }
    ORDER = ["Happy","Neutral","Fear","Surprise","Sad","Angry","Disgust"]

    total_emoc = 0
    suma_conf = 0.0
    dist_counts = {k: 0 for k in ORDER}

    for frame in frames_list:
        for emo in frame.get("emociones", []):
            raw = (emo.get("emotion") or "").strip().lower()
            canon = EMO_MAP.get(raw)
            if canon:
                dist_counts[canon] += 1
                total_emoc += 1
                try:
                    suma_conf += float(emo.get("confidence", 0.0))
                except Exception:
                    pass

    conf_prom = (suma_conf / total_emoc) if total_emoc > 0 else 0.0

    def _fmt_dist(counts: dict) -> dict:
        total = sum(counts.values()) or 1
        out = {}
        for k in ORDER:
            v = int(counts.get(k, 0))
            out[k] = f"{(100.0 * v / total):.1f}% ({v})" if v else "—"
        return out

    return {
        "frames": total_frames,
        "emociones_detectadas": total_emoc,
        "confianza_promedio": f"{conf_prom:.0%}",
        "distribucion_emociones": _fmt_dist(dist_counts),
    }


# === PATCH END ===


st.set_page_config(
    page_title="Análisis Emocional Multimodal",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from backend.pipeline import PipelineAnalisisEmocional
    from backend.generador_informes import GeneradorInformes
    from backend.email_sender import EmailSender
except ImportError as e:
    st.error(f"Error importando módulos: {e}")
    st.stop()

def load_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;900&display=swap');

    :root {
        --primary: #42A5F5;
        --secondary: #1976D2;
        --accent: #4FC3F7;
        --bg-dark: #0B1924;
        --panel-bg: #132937;
        --text-light: #E3F2FD;
        --text-muted: #90CAF9;
        --border-light: rgba(255,255,255,0.08);
    }

    html, body, [class*="st-"] {
        font-family: 'Nunito', sans-serif !important;
        background-color: var(--bg-dark) !important;
        color: var(--text-light) !important;
    }

    /* === HEADER === */
    .main-header {
        background: linear-gradient(120deg, var(--secondary), var(--accent));
        padding: 1.8rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        animation: fadeInDown 0.9s ease-in-out;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: var(--text-light);
        font-size: 2.4rem;
        margin-bottom: .3rem;
        font-weight: 900;
    }
    .main-header p {
        color: rgba(255,255,255,.9);
        font-size: 1.1rem;
        font-weight: 600;
    }

    /* === SECCIONES === */
    .upload-section {
        background: var(--panel-bg);
        padding: 1.5rem;
        border-radius: 18px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.35);
        margin-bottom: 1.8rem;
        border: 1px solid var(--border-light);
    }
    .upload-section h2 {
        text-align: center;
        color: var(--accent);
        font-weight: 800;
        margin-bottom: 1rem;
    }

    /* === PESTAÑAS === */
    .stTabs [role="tablist"] {
        border-bottom: 2px solid var(--border-light);
        margin-bottom: 1rem;
        justify-content: center;
    }
    .stTabs [role="tab"] {
        padding: .7rem 1.2rem;
        font-weight: 700;
        color: var(--accent);
        border-radius: 10px 10px 0 0;
        transition: all 0.25s ease-in-out;
        background: rgba(255,255,255,0.02);
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent);
        color: #0B1924;
        box-shadow: 0 -2px 12px rgba(79,195,247,0.4);
    }

    /* === TARJETAS DE MÉTRICAS === */
    .metric-card {
        background: linear-gradient(135deg, var(--secondary), var(--accent));
        color: white;
        padding: 1rem;
        border-radius: 14px;
        text-align: center;
        margin: 0.4rem;
        box-shadow: 0 4px 18px rgba(0,0,0,0.3);
        transition: transform 0.2s ease;
    }
    .metric-card:hover { transform: translateY(-3px); }
    .metric-value { font-size: 1.8rem; font-weight: 800; }
    .metric-label { font-size: 0.9rem; opacity: 0.95; }

    /* === PANEL GENERAL === */
    .panel {
        background: var(--panel-bg);
        border: 1px solid var(--border-light);
        border-radius: 14px;
        padding: 1.3rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.25);
        animation: fadeIn 0.8s ease;
        margin-bottom: 1rem;
    }

    /* === TÍTULOS Y SUBSECCIONES === */
    .section-title {
        font-weight: 800;
        font-size: 1.2rem;
        color: var(--accent);
        margin: 1rem 0 0.5rem 0;
    }
    .info-box {
        background: rgba(79,195,247,0.08);
        border-left: 4px solid var(--accent);
        padding: .8rem 1rem;
        border-radius: 8px;
        margin: .6rem 0;
        color: var(--text-light);
        font-weight: 500;
    }

    /* === BOTONES === */
    .stButton>button {
        background: var(--accent);
        color: #0B1924;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: .7rem 1.3rem;
        transition: all 0.25s ease;
        box-shadow: 0 4px 12px rgba(79,195,247,0.35);
    }
    .stButton>button:hover {
        background: var(--primary);
        color: white;
        transform: scale(1.03);
    }

    /* === ANIMACIONES === */
    @keyframes fadeInDown {
        0% { opacity: 0; transform: translateY(-20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    /* ====== Dashboard de Métricas (centrado + responsive) ====== */
    .kpi-section{max-width:1100px;margin:0 auto;}
    .kpi-grid{
    display:grid;
    grid-template-columns:repeat(4,minmax(180px,1fr));
    gap:16px;
    }
    .kpi-card{
    background:linear-gradient(135deg,var(--secondary),var(--accent));
    color:#fff; border-radius:14px;
    padding:16px 18px; box-shadow:0 4px 14px rgba(0,0,0,.28);
    }
    .kpi-label{font-weight:700;font-size:.95rem;opacity:.95;margin-bottom:6px;}
    .kpi-value{font-size:2.2rem;font-weight:900;line-height:1.05;}
    .kpi-sub{font-size:.8rem;opacity:.9;margin-top:6px;}

    .total-strip{
    background:rgba(79,195,247,.12);
    border:1px solid var(--border-light);
    border-left:4px solid var(--accent);
    border-radius:12px; padding:14px 16px;
    margin-top:16px; text-align:center; color:var(--text-light);
    box-shadow:0 4px 12px rgba(0,0,0,.25);
    }

    /* breakpoints */
    @media (max-width: 1100px){
    .kpi-grid{grid-template-columns:repeat(3,minmax(160px,1fr));}
    }
    @media (max-width: 820px){
    .kpi-grid{grid-template-columns:repeat(2,minmax(150px,1fr));}
    }
    @media (max-width: 520px){
    .kpi-grid{grid-template-columns:1fr;}
    }
        /* ====== Emociones: tabla + stats (dark, limpio) ====== */
    .emotion-section{max-width:1200px;margin:0 auto;}
    .tbl-card{
    background: var(--panel-bg);
    border:1px solid var(--border-light);
    border-radius:14px;
    padding:12px 12px 6px;
    box-shadow:0 4px 14px rgba(0,0,0,.22);
    }
    .tbl-title{font-weight:800;color:var(--accent);margin:0 0 8px 4px;}

    .stats-grid{
    display:grid;
    grid-template-columns: repeat(4, minmax(180px,1fr));
    gap:16px;
    margin-top:16px;
    }
    .stat-card{
    background: rgba(255,255,255,0.03);
    border:1px solid var(--border-light);
    border-radius:14px;
    padding:16px;
    box-shadow:0 4px 12px rgba(0,0,0,.18);
    }
    .stat-title{font-weight:700;color:var(--text-muted);font-size:.9rem;margin-bottom:6px;}
    .stat-value{font-size:1.6rem;font-weight:900;color:var(--text-light);line-height:1.15;}
    .stat-sub{font-size:.85rem;color:var(--text-muted);margin-top:2px;}

    .dist-card{grid-column:1/-1;}
    .dist-list{margin:.3rem 0 0 0;padding-left:1rem;}
    .dist-list li{margin:.25rem 0;}

    @media (max-width: 980px){
    .stats-grid{grid-template-columns: repeat(2, minmax(160px,1fr));}
    }
    @media (max-width: 560px){
    .stats-grid{grid-template-columns:1fr;}
    }


    </style>
    """, unsafe_allow_html=True)


def render_header():
    st.markdown("""
    <style>
      .app-hero{ text-align:center; margin-top:-26px; margin-bottom:18px; }
      .app-hero h1{
        display:inline-block; font-weight:900;
        font-size: clamp(34px, 4.3vw, 56px);
        color:#fff; background:linear-gradient(90deg,#42a5f5,#4fc3f7);
        padding: 18px 26px; border-radius:18px; box-shadow:0 4px 20px rgba(79,195,247,.30);
      }
      .app-hero p{ color:#b3e5fc; margin-top:6px; font-size: clamp(13px,1.2vw,16px); }
      .section-title{ text-align:center; margin:6px 0 10px 0; }
      .section-title h2{ margin:0; font-weight:800; font-size: clamp(22px, 2.4vw, 30px); color:#1976d2; }

      .grid{ display:flex; gap:20px; align-items:stretch; }
      .card{
        background:#0b1924; border:1px solid rgba(255,255,255,.06);
        border-radius:14px; padding:14px 14px 10px 14px;
        box-shadow:0 8px 20px rgba(0,0,0,.22); width:100%;
      }
      .uploader-title{
        text-align:center; font-size:1.18rem; font-weight:700; color:#4FC3F7; margin:2px 0 8px 0;
      }

      .tips-box{
        background:rgba(79,195,247,.08);
        border:1px solid rgba(79,195,247,.25);
        border-radius:12px;
        padding:14px 18px;
        margin-top:12px;
      }
      .tips-box h4{ color:#4FC3F7; margin-bottom:6px; font-size:1.05rem; font-weight:700; }
      .tips-box ul{ color:#b3e5fc; margin:0; padding-left:20px; font-size:0.95rem; }
      .tips-box li{ margin-bottom:4px; }

      .stTextInput label, .stNumberInput label, .stSelectbox label, .stTextArea label{
        color:#b3e5fc!important; font-weight:600!important;
      }
      .stTextInput input, .stNumberInput input, .stSelectbox select, .stTextArea textarea{
        background:rgba(255,255,255,.94)!important; color:#212121!important;
        border-radius:10px!important; font-weight:500!important;
      }

      .cta-bar{ display:flex; justify-content:flex-end; margin-top:10px; }
      @media (max-width: 992px){
        .grid{ flex-direction:column; }
        .cta-bar{ justify-content:center; }
      }
    </style>
    """, unsafe_allow_html=True)

    # ---------- HERO ----------
    st.markdown("""
      <div class="app-hero">
        <h1>🧠 EmoKids – Análisis Emocional Multimodal</h1>
        <p>Comprendé las emociones. Conectá con la esencia.</p>
      </div>
    """, unsafe_allow_html=True)

    # ---------- TÍTULO SECCIÓN ----------
    st.markdown('<div class="section-title"><h2>🎬 Cargar Video e Información del Participante</h2></div>', unsafe_allow_html=True)

    # ---------- GRID 2 COLUMNAS ----------
    col_left, col_right = st.columns([1, 1])

    # IZQUIERDA: uploader + consejos
    with col_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="uploader-title">📼 Seleccioná un video</div>', unsafe_allow_html=True)
        video_file = st.file_uploader(" ", type=["mp4","avi","mov","mkv","mpeg4"], label_visibility="collapsed")

        st.markdown("""
        <div class="tips-box">
          <h4>💡 Consejos para un mejor análisis</h4>
          <ul>
            <li>Asegurate de que el rostro del niño/a sea visible durante todo el video.</li>
            <li>Graba en un ambiente con buena iluminación y poco ruido.</li>
            <li>Intentá que el video dure al menos 30 segundos.</li>
            <li>Si hay audio, hablá claro y sin música de fondo.</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # DERECHA: formulario con campo “Rol”
    with col_right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        with st.form("datos_participante"):
            nombre = st.text_input("🙂 Nombre del niño/a")
            edad = st.number_input("🎂 Edad", min_value=1, max_value=99, value=6)
            diagnostico = st.selectbox("🧩 Diagnóstico", ["Autismo/TEA","TDAH","Síndrome de Down","Otro"])
            rol = st.selectbox("👤 Rol del participante", ["Padre/Madre/Tutor", "Docente", "Terapeuta", "Otro"])
            contexto = st.text_area("🎬 Contexto del video", placeholder="Ej: sesión de juego libre en casa o terapia del lenguaje.")
            st.form_submit_button("Guardar información")
        st.markdown('</div>', unsafe_allow_html=True)

    # CTA
    st.markdown('<div class="cta-bar">', unsafe_allow_html=True)
    run_clicked = st.button("🧠  Ejecutar Análisis Completo", type="primary", key="run_full_main", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    return video_file, nombre, edad, diagnostico, rol, contexto, run_clicked



def render_sidebar():
    st.sidebar.markdown("### ⚙️ Configuración del Análisis")
    
    st.sidebar.markdown("#### 📹 Video a Analizar")
    video_file = st.sidebar.file_uploader(
        "Selecciona un video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Formatos soportados: MP4, AVI, MOV, MKV"
    )
    
    st.sidebar.markdown("#### 🔧 Configuraciones Técnicas")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        models_dir = st.text_input("Directorio de modelos", value="./models")
    
    with col2:
        language = st.selectbox("Idioma del audio", ["es-ES", "en-US", "es-MX", "es-AR"])
    
    with st.sidebar.expander("⚡ Configuraciones Avanzadas"):
        intervalo_analisis = st.slider("Intervalo de análisis (ms)", 500, 5000, 1000, 250)
        umbral_confianza = st.slider(
            "Umbral de confianza", 
            0.01, 0.9, 0.05, 0.01,
            help="Valor bajo (0.05-0.15) detecta más emociones."
        )
        guardar_frames = st.checkbox("Guardar fotogramas detectados", value=True)
        
        if umbral_confianza > 0.3:
            st.warning(f"Umbral {umbral_confianza:.2f} es alto. Puede descartar detecciones.")
        elif umbral_confianza < 0.10:
            st.info(f"Umbral {umbral_confianza:.2f} es óptimo.")
    
    st.sidebar.markdown("#### 👶 Información del Participante")
    
    datos_personales = {}
    configuracion = {}
    
    with st.sidebar.form("datos_personales"):
        nombre = st.text_input("Nombre", placeholder="Nombre del niño")
        edad = st.number_input("Edad", min_value=1, max_value=99, value=5)
        
        diagnostico = st.selectbox(
            "Diagnóstico",
            [
                "",
                "Autismo/TEA",
                "TDAH",
                "Síndrome de Down",
                "Parálisis Cerebral",
                "Discapacidad Intelectual",
                "Trastornos del Lenguaje",
                "Otro"
            ]
        )

        if diagnostico == "Otro":
            diagnostico = st.text_input("Especificar diagnóstico")

        rol_usuario = st.selectbox(
            "Tu rol",
            ["Padre/Madre", "Educador", "Terapeuta", "Investigador", "Otro"]
        )
        
        contexto_video = st.text_area(
            "Contexto del video",
            placeholder="Describe brevemente la situación o entorno del video.",
            height=100
        )

        submit_info = st.form_submit_button("Guardar Información", key="guardar_info_sidebar")

    datos_personales = {
        "nombre": nombre,
        "edad": edad,
        "diagnostico": diagnostico,
        "rol_usuario": rol_usuario,
        "contexto_video": contexto_video
    }

    
    configuracion = {
        "intervalo_analisis_ms": intervalo_analisis,
        "umbral_confianza": umbral_confianza,
        "guardar_frames": guardar_frames
    }
    
    return video_file, models_dir, language, datos_personales, configuracion

def render_audio_analysis_section(audio_results: dict):
    import os
    import pandas as pd
    import streamlit as st

    audio = audio_results or {}
    feats = audio.get("features") or {}
    mfcc_mean = feats.get("mfcc_mean") or []
    transcript_lines = audio.get("transcript") or []
    if isinstance(transcript_lines, str):
        transcript_lines = [transcript_lines]
    transcript_lines = [l for l in transcript_lines if str(l).strip()]

    spec_path = audio.get("spectrogram_png")
    mfcc_img_path = audio.get("mfcc_png")

    st.markdown("""
    <style>
      .section-audio h2 {
        font-size: 1.8rem;
        font-weight: 800;
        color: #4fc0d7;
        text-align: center;
        border-bottom: 2px solid rgba(79,192,215,0.3);
        padding-bottom: 6px;
        margin-bottom: 20px;
      }
      .transcript-box {
        background-color: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 12px 16px;
        margin-top: 10px;
        line-height: 1.6;
      }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-audio'>", unsafe_allow_html=True)
    st.markdown("<h2>🎧 Análisis de Audio</h2>", unsafe_allow_html=True)

    # ===== Primera fila: tabla y transcripción =====
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Promedio por Coeficiente (MFCC)")
        if mfcc_mean:
            df = pd.DataFrame({
                "Coeficiente": [f"c{i+1}" for i in range(len(mfcc_mean))],
                "Valor": mfcc_mean
            })
            st.dataframe(df.style.format({"Valor": "{:,.3f}"}), use_container_width=True, hide_index=True)
        else:
            st.caption("No hay datos MFCC disponibles.")

    with col2:
        st.markdown("#### 🗣️ Transcripción del Audio")
        if transcript_lines:
            st.markdown("<div class='transcript-box'>" + "<br>".join(f"• {l}" for l in transcript_lines) + "</div>", unsafe_allow_html=True)
        else:
            st.caption("⚠️ No se encontró transcripción disponible.")

    # ===== Segunda fila: gráficos =====
    st.markdown("### 🎛️ Visualizaciones de Audio")
    col3, col4 = st.columns(2)

    with col3:
        if spec_path and os.path.exists(str(spec_path)):
            st.image(spec_path, caption="Espectrograma (Mel)", use_container_width=True)
        else:
            st.caption("No se encontró espectrograma.")

    with col4:
        if mfcc_img_path and os.path.exists(str(mfcc_img_path)):
            st.image(mfcc_img_path, caption="Mapa MFCC", use_container_width=True)
        else:
            st.caption("No se encontró imagen MFCC.")

    # ===== Última fila: recomendaciones =====
    st.markdown("### 💡 Recomendaciones de Audio")
    recs = []
    voiced_ratio = audio.get("voiced_ratio")
    tempo = feats.get("tempo")

    if isinstance(voiced_ratio, (int, float)):
        if voiced_ratio < 0.10:
            recs.append("🎙️ Elevar captación de voz: acercar micrófono o reducir ruido ambiente.")
        elif voiced_ratio < 0.25:
            recs.append("🎚️ Voz baja: grabar en ambiente cerrado y más cerca del micrófono.")
        else:
            recs.append("✅ Detección de voz adecuada.")
    else:
        recs.append("⚠️ No se pudo estimar el porcentaje de voz (VAD).")

    if isinstance(tempo, (int, float)):
        if tempo < 60:
            recs.append("🕐 Tempo bajo: habla pausada. Usar preguntas abiertas con pausas largas.")
        elif tempo > 120:
            recs.append("⚡ Tempo alto: habla rápida. Reforzar con pausas y consignas cortas.")
        else:
            recs.append("🎵 Tempo estable: ritmo natural y adecuado.")
    else:
        recs.append("⚠️ No se pudo estimar el tempo.")

    st.markdown("<ul>" + "".join(f"<li>{r}</li>" for r in recs) + "</ul>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)




        
def display_metrics_dashboard(results: dict):
    """
    Dashboard de métricas con diseño profesional, 2 filas equilibradas de 3 columnas,
    íconos y efecto de iluminación neón cyan.
    """
    # ---------- CSS ----------
    st.markdown("""
    <style>
      .metric-box {
        background: linear-gradient(135deg, #0D47A1 0%, #26C6DA 100%);
        border-radius: 18px;
        text-align: center;
        padding: 20px 14px;
        color: #E3F2FD;
        box-shadow: 0 0 10px rgba(38,198,218,0.4);
        transition: all 0.3s ease;
        border: 1px solid rgba(38,198,218,0.4);
        position: relative;
        overflow: hidden;
      }

      /* Glow suave */
      .metric-box::before {
        content: "";
        position: absolute;
        top: -2px; left: -2px; right: -2px; bottom: -2px;
        border-radius: 20px;
        background: radial-gradient(circle at 50% 0%, rgba(79,195,247,0.6), transparent 70%);
        opacity: 0;
        transition: opacity 0.4s ease;
      }
      .metric-box:hover::before { opacity: 1; }

      .metric-box:hover {
        transform: translateY(-4px);
        box-shadow: 0 0 18px rgba(79,195,247,0.7);
        border-color: rgba(79,195,247,0.6);
      }

      .metric-icon {
        font-size: 28px;
        margin-bottom: 4px;
        display: block;
        color: #B3E5FC;
        text-shadow: 0 0 10px rgba(79,195,247,0.7);
      }
      .metric-label {
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 4px;
        color: #BBDEFB;
        letter-spacing: 0.4px;
      }
      .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF;
      }
    </style>
    """, unsafe_allow_html=True)

    # ---------- Datos ----------
    metrics = results.get("metrics", {})
    audio = results.get("audio", {})
    emociones = results.get("emociones", [])
    alertas = results.get("alertas", [])

    frames = metrics.get("frames_analizados", len(emociones))
    rostros = metrics.get("rostros_detectados", len(emociones))
    palabras = audio.get("palabras_totales", 0)
    total_emoc = metrics.get("total_emociones", rostros)
    total_alertas = len(alertas) if isinstance(alertas, list) else alertas
    informes_generados = 6  # 🔹 Valor fijo o dinámico más adelante

    # ---------- Render ----------
    st.markdown('<h2 style="text-align:center; color:#E3F2FD;">📊 Dashboard de Métricas</h2>', unsafe_allow_html=True)

    metric_items = [
        ("📽️", "Marcos analizados", frames),
        ("😊", "Rostros detectados", rostros),
        ("🗣️", "Palabras detectadas", palabras),
        ("⚠️", "Alertas", total_alertas),
        ("💫", "Total de emociones", total_emoc),
        ("💾", "Informes generados", informes_generados)
    ]

    # ===== Primera fila =====
    col1, col2, col3 = st.columns(3)
    for i, col in enumerate([col1, col2, col3]):
        icon, label, val = metric_items[i]
        col.markdown(
            f'<div class="metric-box">'
            f'<span class="metric-icon">{icon}</span>'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{val}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    # ===== Segunda fila =====
    col4, col5, col6 = st.columns(3)
    for i, col in enumerate([col4, col5, col6], start=3):
        icon, label, val = metric_items[i]
        col.markdown(
            f'<div class="metric-box">'
            f'<span class="metric-icon">{icon}</span>'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{val}</div>'
            f'</div>',
            unsafe_allow_html=True
        )


def display_emotions_analysis(results):
    """
    Muestra el análisis de emociones faciales:
      - Corrige estructuras y claves del pipeline.
      - Muestra tabla y estadísticas limpias y funcionales.
    """
    import pandas as pd

    # --- Detección de origen de datos ---
    emociones_raw = []
    if isinstance(results, dict):
        for k in ["emociones", "emociones_faciales", "frames", "resultados", "data"]:
            if k in results:
                emociones_raw = results[k]
                break
    elif isinstance(results, list):
        emociones_raw = results
    else:
        st.warning("No se detectaron resultados válidos.")
        return

    # --- Normalización robusta ---
    rows = []
    for item in emociones_raw:
        # Compatibilidad con outputs del pipeline
        frame = item.get("frame") or item.get("id") or 0
        tiempo = (
            item.get("time_s")
            or item.get("tiempo")
            or item.get("timestamp")
            or item.get("ts")
            or 0
        )
        if isinstance(tiempo, (int, float)) and tiempo > 1e10:
            tiempo = round(tiempo / 1000.0, 2)  # convertir de timestamp crudo a segs
        emo = item.get("emotion") or item.get("emocion") or item.get("label") or "neutral"
        conf = item.get("confidence") or item.get("confianza") or 0.0

        rows.append(
            {
                "Frame": frame,
                "Tiempo (s)": round(float(tiempo), 2),
                "Emoción": emo,
                "Confianza": round(float(conf), 3),
            }
        )

    df = pd.DataFrame(rows)

    st.markdown('<div class="emotion-section">', unsafe_allow_html=True)
    st.markdown("## Análisis de Emociones Faciales")

    if df.empty:
        st.info("No se detectaron emociones.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    # --- Tabla ---
    st.markdown(
        '<div class="tbl-card"><div class="tbl-title">Tabla detallada</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        df,
        use_container_width=True,
        height=min(400, 36 + 30 * min(len(df), 12)),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # --- Cálculos ---
    total = len(df)
    counts = df["Emoción"].value_counts()
    pred_emo = counts.idxmax() if not counts.empty else "-"
    pred_pct = (counts.max() / total * 100) if total > 0 else 0
    dist = (counts / total * 100).round(1)

    # --- Estadísticas visuales ---
    st.markdown('<div class="stats-grid">', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-title">Emoción predominante</div>
            <div class="stat-value">{pred_emo}</div>
            <div class="stat-sub">↑ {pred_pct:.1f}%</div>
        </div>
        <div class="stat-card">
            <div class="stat-title">Detecciones totales</div>
            <div class="stat-value">{total}</div>
        </div>
        <div class="stat-card">
            <div class="stat-title">Emociones distintas</div>
            <div class="stat-value">{len(dist)}</div>
        </div>
        <div class="stat-card dist-card">
            <div class="stat-title">Distribución</div>
            <ul class="dist-list">
                {''.join([f'<li>{emo}: {pct}% ({counts[emo]})</li>' for emo, pct in dist.items()])}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div></div>", unsafe_allow_html=True)

               

def _fmt_segundos(s):
    try:
        s = float(s)
        m, s = divmod(int(round(s)), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"
    except:
        return "N/D"

def _recomendaciones_audio(audio):
    """
    Reglas simples y seguras (no clínicas) basadas en las métricas de audio_api.
    Devuelve una lista de dicts {title, text}.
    """
    recs = []
    if not audio or "error" in audio:
        return recs

    voiced = audio.get("voiced_ratio", None)       # 0..1
    feats  = audio.get("features", {}) or {}
    rms    = feats.get("rms", None)                # ~0..0.2 (depende de la normalización)
    tempo  = feats.get("tempo", None)              # BPM estimado
    emo    = (audio.get("emotion") or "neutral").lower()

    # 1) Participación vocal (VAD)
    if isinstance(voiced, (int, float)):
        if voiced < 0.25:
            recs.append({
                "title": "Aumentar participación vocal",
                "text": f"Proporción de voz baja ({voiced*100:.0f}%). Usá consignas breves, turnos Q/A y apoyos visuales."
            })
        elif voiced > 0.70:
            recs.append({
                "title": "Regular ritmo comunicativo",
                "text": f"Proporción de voz alta ({voiced*100:.0f}%). Introducí pausas, respiración guiada y señalización de turnos."
            })

    # 2) Intensidad (RMS)
    if isinstance(rms, (int, float)):
        if rms < 0.02:
            recs.append({
                "title": "Incrementar la intensidad de habla",
                "text": "Intensidad baja. Practicá proyección con lectura corta en voz alta y feedback del volumen."
            })
        elif rms > 0.08:
            recs.append({
                "title": "Suavizar intensidad",
                "text": "Intensidad elevada. Probá juegos de susurros, refuerzo positivo de tonos suaves y control de distancia al micrófono."
            })

    # 3) Ritmo / Tempo
    if isinstance(tempo, (int, float)):
        if tempo < 70:
            recs.append({
                "title": "Activar el tempo",
                "text": "Ritmo vocal lento. Sumá actividades rítmicas (palmas, metrónomo) y consignas con cadencia."
            })
        elif tempo > 140:
            recs.append({
                "title": "Bajar revoluciones",
                "text": "Ritmo acelerado. Introducí pausas de 2–3 s entre turnos y respiración 4-4-4."
            })

    # 4) Señal emocional (placeholder)
    if emo in ("angry", "sad", "fear"):
        recs.append({
            "title": "Contener desde lo vocal",
            "text": f"Señal emocional detectada en audio: {emo.title()}. Modelá tono calmado, hablá más lento y validá la emoción antes de seguir."
        })

    if not recs:
        recs.append({
            "title": "Continuar el plan actual",
            "text": "No se detectaron alertas relevantes. Mantené la estrategia y aumentá gradualmente la complejidad."
        })
    return recs
# --- Fallback: generar espectrograma y MFCC si faltan ---
def _generar_spec_y_mfcc_desde_wav(wav_path: str, out_png: str) -> dict:

    matplotlib.use("Agg")

    p_wav = Path(wav_path)
    if not p_wav.exists():
        raise FileNotFoundError(f"No existe el WAV: {wav_path}")

    # Carga (normalizamos a 16 kHz mono)
    y, sr = librosa.load(str(p_wav), sr=16000, mono=True)
    dur = float(len(y) / 16000.0)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1).tolist()

    # RMS y tempo
    rms = float(np.mean(librosa.feature.rms(y=y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=16000)

    # Espectrograma (Mel)
    p_png = Path(out_png)
    p_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 3))
    S = librosa.feature.melspectrogram(y=y, sr=16000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, sr=16000, x_axis='time', y_axis='mel')
    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel-Spectrogram")
    plt.tight_layout()
    plt.savefig(str(p_png), dpi=150)
    plt.close()

    return {
        "sr": 16000,
        "duration_s": dur,
        "features": {"mfcc_mean": mfcc_mean, "rms": rms, "tempo": float(tempo)},
        "spectrogram_png": str(p_png),
    }



import os, json
from glob import glob
from typing import Dict

# Asegurate arriba del archivo:
# import os, json
# from glob import glob
# from typing import Dict

# Helpers arriba del archivo si no están:
# import os, json
# from glob import glob
# from typing import Dict, Any


def _first_present(d: dict, keys: list, default=None):
    """Devuelve el primer valor existente de una lista de claves (nivel actual)."""
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default

def _to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def _cargar_audio_desde_ultimo_json() -> dict:
    archivos = sorted(
        glob("./resultados/**/exportaciones/*.json", recursive=True),
        key=lambda p: os.path.getmtime(p),
        reverse=True
    )
    if not archivos:
        return {}
    try:
        with open(archivos[0], "r", encoding="utf-8") as f:
            data = json.load(f)
        audio = data.get("audio") or data.get("audio_api") or {}
        return audio.get("data", audio) or {}
    except Exception:
        return {}

def _buscar_png(patterns):
    cand = []
    for pat in patterns:
        cand += glob(pat, recursive=True)
    if not cand:
        return None
    cand = sorted(cand, key=lambda p: os.path.getmtime(p), reverse=True)
    return cand[0]

def _to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def _rget(d, key_aliases, default=None):
    """
    Busca recursivamente la primera clave de key_aliases presente en cualquier
    nivel (dicts/listas). Devuelve el primer valor no vacío encontrado.
    """
    if isinstance(d, dict):
        for k in key_aliases:
            if k in d and d[k] not in (None, "", [], {}):
                return d[k]
        for v in d.values():
            got = _rget(v, key_aliases, None)
            if got is not None:
                return got
    elif isinstance(d, list):
        for item in d:
            got = _rget(item, key_aliases, None)
            if got is not None:
                return got
    return default

def display_recommendations(recomendaciones):
    import streamlit as st

    st.markdown("""
    <style>
      .recs-wrapper {
        background: linear-gradient(180deg, rgba(10,25,41,0.6) 0%, rgba(10,25,41,0.85) 100%);
        border: 1px solid rgba(79,195,247,0.18);
        border-radius: 20px;
        padding: 24px 28px 18px 28px;
        margin-top: 16px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.35);
        animation: fadeIn 0.8s ease-in-out;
      }
      @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
      }
      .recs-title {
        display:flex; gap:12px; align-items:center;
        margin-bottom:18px;
      }
      .recs-title-icon {
        background: radial-gradient(circle at 30% 30%, #4fc3f7, #1976d2);
        width:42px; height:42px;
        border-radius:12px;
        display:flex; align-items:center; justify-content:center;
        font-size:22px; color:white;
        box-shadow: inset 0 0 6px rgba(255,255,255,0.2);
      }
      .recs-title-text {
        font-weight:800;
        font-size:1.2rem;
        color:#e3f2fd;
        letter-spacing:.02rem;
      }
      .rec-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(79,195,247,0.12);
        border-radius: 14px;
        padding: 14px 16px 12px 16px;
        margin-bottom: 12px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }
      .rec-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 4px 15px rgba(79,195,247,0.25);
      }
      .rec-badge {
        display:inline-block;
        background: rgba(79,195,247,0.22);
        border-radius:999px;
        padding: 3px 10px;
        font-size:.72rem;
        font-weight:700;
        color:#e3f2fd;
        margin-bottom:4px;
      }
      .rec-title {
        font-weight:700;
        color:#ffffff;
        margin-bottom:4px;
        font-size:1rem;
      }
      .rec-text {
        color:#b3e5fc;
        font-size:.88rem;
        line-height:1.5;
      }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='recs-wrapper'>", unsafe_allow_html=True)
    st.markdown("""
      <div class="recs-title">
        <div class="recs-title-icon">💡</div>
        <div class="recs-title-text">Recomendaciones Personalizadas</div>
      </div>
    """, unsafe_allow_html=True)

    if not recomendaciones:
        st.markdown("<p style='color:#90caf9'>No hay recomendaciones disponibles.</p>", unsafe_allow_html=True)
    else:
        for idx, rec in enumerate(recomendaciones, 1):
            if isinstance(rec, dict):
                title = rec.get("title", f"Recomendación {idx}")
                text = rec.get("text", "")
            else:
                title = f"Recomendación {idx}"
                text = str(rec)

            st.markdown(f"""
            <div class="rec-card">
              <div class="rec-badge">#{idx}</div>
              <div class="rec-title">{title}</div>
              <div class="rec-text">{text}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
    
def display_recommendations(recomendaciones):
    import streamlit as st

    st.markdown("""
    <style>
      .recs-wrapper {
        background: linear-gradient(180deg, rgba(10,25,41,0.6) 0%, rgba(10,25,41,0.85) 100%);
        border-radius: 20px;
        padding: 28px 28px 20px 28px;
        margin-top: 18px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.35);
        animation: fadeIn 0.8s ease-in-out;
      }
      @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
      }
      .recs-title {
        display:flex;
        gap:12px;
        align-items:center;
        justify-content:center;   /* 👈 CENTRADO */
        margin-bottom:22px;
        text-align:center;
      }
      .recs-title-icon {
        background: radial-gradient(circle at 30% 30%, #4fc3f7, #1976d2);
        width:46px; height:46px;
        border-radius:14px;
        display:flex; align-items:center; justify-content:center;
        font-size:22px; color:white;
        box-shadow: inset 0 0 8px rgba(255,255,255,0.2);
        flex:0 0 auto;
      }
      .recs-title-text {
        font-weight:800;
        font-size:1.25rem;
        color:#e3f2fd;
        letter-spacing:.02rem;
      }

      /* === GRILLA: 3 POR FILA === */
      .recs-grid {
        display: grid !important;
        grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
        gap: 16px;
        width: 100%;
      }

      .rec-card {
        background: rgba(255,255,255,0.04);
        border: none;
        border-radius: 16px;
        padding: 16px 18px 14px 18px;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        box-shadow: 0 4px 10px rgba(0,0,0,0.25);
        height: 100%;              /* 👈 todas igual de altas */
      }
      .rec-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 18px rgba(79,195,247,0.35);
      }
      .rec-badge {
        display:inline-block;
        background: rgba(79,195,247,0.25);
        border-radius:999px;
        padding: 4px 10px;
        font-size:.7rem;
        font-weight:700;
        color:#e3f2fd;
        margin-bottom:8px;
      }
      .rec-title {
        font-weight:700;
        color:#ffffff;
        margin-bottom:6px;
        font-size:1rem;
      }
      .rec-text {
        color:#b3e5fc;
        font-size:.88rem;
        line-height:1.5;
      }

      /* mobile */
      @media (max-width: 768px){
        .recs-grid{
          grid-template-columns: 1fr;
        }
      }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='recs-wrapper'>", unsafe_allow_html=True)
    st.markdown("""
      <div class="recs-title">
        <div class="recs-title-icon">💡</div>
        <div class="recs-title-text">Recomendaciones Personalizadas</div>
      </div>
    """, unsafe_allow_html=True)

    if not recomendaciones:
        st.markdown("<p style='color:#90caf9; text-align:center;'>No hay recomendaciones disponibles.</p>", unsafe_allow_html=True)
    else:
        # 👇 GRILLA
        st.markdown("<div class='recs-grid'>", unsafe_allow_html=True)
        for idx, rec in enumerate(recomendaciones, 1):
            if isinstance(rec, dict):
                title = rec.get("title", f"Recomendación {idx}")
                text = rec.get("text", "")
            else:
                title = f"Recomendación {idx}"
                text = str(rec)

            # iconito según contenido (opcional, pero queda lindo)
            icon = "🧩"
            lower = text.lower()
            if "voz" in lower or "habla" in lower:
                icon = "🎙️"
            elif "sensorial" in lower or "estimulación" in lower:
                icon = "🌈"
            elif "comunicación" in lower:
                icon = "🗂️"

            st.markdown(f"""
            <div class="rec-card">
              <div class="rec-badge">#{idx}</div>
              <div class="rec-title">{title}</div>
              <div class="rec-text">{icon} {text}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)  # cierre grid

    st.markdown("</div>", unsafe_allow_html=True)  # cierre wrapper


def display_reports_section(results: dict, datos_personales: dict):
    import os
    import streamlit as st

    # ====== ESTILOS ======
    st.markdown("""
    <style>
      .reports-wrapper{
        background: rgba(10,25,41,0.35);
        border: 1px solid rgba(79,195,247,0.10);
        border-radius: 20px;
        padding: 26px 26px 18px 26px;
        margin-top: 14px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
      }
      .reports-title{
        font-size: 1.9rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 16px;
      }
      .reports-subtitle-ok{
        background: rgba(64, 196, 128, 0.12);
        border: 1px solid rgba(64, 196, 128, 0.45);
        color: #b9f6ca;
        font-weight: 600;
        padding: 8px 14px;
        border-radius: 999px;
        display: inline-flex;
        gap: 6px;
        align-items: center;
        margin-bottom: 18px;
      }
      .reports-grid{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        gap: 14px;
        width: 100%;
        margin-top: 12px;
      }
      .report-chip{
        background: rgba(6,23,33,0.35);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 16px;
        padding: 12px 14px 10px 14px;
        display: flex;
        gap: 8px;
        align-items: center;
        justify-content: center;
        color: #fff;
        font-weight: 600;
        transition: transform .2s ease, box-shadow .2s ease;
      }
      .report-chip:hover{
        transform: translateY(-3px);
        box-shadow: 0 4px 12px rgba(79,195,247,0.25);
      }
      .report-icon{
        font-size: 1.1rem;
      }
      @media (max-width: 768px){
        .reports-wrapper{ padding: 20px 14px 14px 14px; }
        .reports-title{ font-size: 1.55rem; }
      }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='reports-wrapper'>", unsafe_allow_html=True)
    st.markdown("<div class='reports-title'>Generar y Descargar Reportes</div>", unsafe_allow_html=True)

    # ====== BOTÓN PRINCIPAL ======
    col_btn, _ = st.columns([1, 2])
    with col_btn:
        if st.button("📄 Generar Todos los Informes", type="primary", use_container_width=True, key="btn_gen_informes"):
            # 👇 acá usamos TU lógica original que ya tenías en ese archivo
            try:
                from backend.generador_informes import GeneradorInformes  # 1) PROBABLE UBICACIÓN
            except Exception:
                try:
                    from generador_informes import GeneradorInformes  # 2) OTRA UBICACIÓN
                except Exception:
                    GeneradorInformes = None

            if GeneradorInformes is not None:
                try:
                    gen_informes = GeneradorInformes()
                    archivos = gen_informes.generar_todos_informes(
                        datos_analisis=results,
                        info_personal=datos_personales
                    )
                    st.session_state.informes_generados = archivos
                    st.session_state.informes_ok = True
                except Exception as e:
                    st.error(f"Error generando informes: {e}")
                    st.session_state.informes_ok = False
            else:
                st.error("No se encontró el módulo del generador de informes. Revisá el import.")
                st.session_state.informes_ok = False

    # ====== MOSTRAR SUBTÍTULO SOLO SI SE GENERARON ======
    informes = st.session_state.get("informes_generados", {})
    informes_ok = st.session_state.get("informes_ok", False)

    if informes_ok and informes:
        st.markdown("""
        <div class="reports-subtitle-ok">
          ✅ <span>Informes generados correctamente</span>
        </div>
        """, unsafe_allow_html=True)

    # ====== DESCARGAS EN GRILLA (FILA) ======
    if informes_ok and informes:
        st.markdown("#### Descargar Archivos")

        # orden que queremos mostrar
        archivos = [
            ("📊", "Histograma", "histograma"),
            ("🔥", "Heatmap", "heatmap"),
            ("📈", "Confianza", "confianza"),
            ("📰", "HTML", "html"),
            ("📝", "Resumen", "resumen"),
            ("📉", "CSV", "csv"),
            ("🔗", "JSON", "json"),
        ]

        # estilos para que los download_button parezcan chips
        st.markdown("""
        <style>
        .dl-chip > button {
            background: rgba(6,23,33,0.35) !important;
            border: 1px solid rgba(255,255,255,0.09) !important;
            border-radius: 16px !important;
            padding: 10px 14px !important;
            color: #fff !important;
            font-weight: 600 !important;
            width: 100% !important;
        }
        .dl-chip > button:hover {
            background: rgba(6,23,33,0.65) !important;
            box-shadow: 0 4px 12px rgba(79,195,247,0.25);
        }
        </style>
        """, unsafe_allow_html=True)

        # hacemos filas de a 3
        cols_per_row = 3
        for i in range(0, len(archivos), cols_per_row):
            row = archivos[i:i+cols_per_row]
            cols = st.columns(len(row))
            for col, (icon, label, key) in zip(cols, row):
                path = informes.get(key)
                with col:
                    if path and os.path.exists(path):
                        with open(path, "rb") as f:
                            st.download_button(
                                label=f"{icon}  {label}",
                                data=f,
                                file_name=os.path.basename(path),
                                mime="application/octet-stream",
                                key=f"dl_{key}",
                                help=f"Descargar {label}",
                                use_container_width=True,
                            )
                        st.markdown("<div class='dl-chip'></div>", unsafe_allow_html=True)
                    else:
                        st.markdown(
                            f"<div class='dl-chip' style='opacity:.4; text-align:center; padding:10px 0;'>🚫 {label}</div>",
                            unsafe_allow_html=True
                        )



                    

import streamlit as st
from typing import Dict
import io, json
import logging

# Import robusto
try:
    from backend.email_sender import EmailSender
except Exception:
    from email_sender import EmailSender


def display_email_section(results: Dict, datos_personales: Dict):
    """
    Envía los reportes por mail usando las credenciales fijas de config_email.json.
    Muestra los adjuntos que realmente va a mandar.
    """
    import os, io, json, logging, time
    import streamlit as st

    st.markdown("### ✉️ Envío automático desde la cuenta oficial de EmoKids")
    st.info("Los correos se envían desde la cuenta institucional configurada.")

    # --- 1) Cargar credenciales ---
    try:
        with open("config_email.json", "r", encoding="utf-8") as f:
            config = json.load(f)
            email_remitente = config["email_emisor"]
            email_password = config["password_aplicacion"]
    except Exception as e:
        st.error(f"No se pudo cargar config_email.json: {e}")
        return

    # --- 2) Inputs del usuario ---
    emails_destinatarios = st.text_area(
        "Destinatarios (separados por comas)",
        placeholder="padre@example.com, docente@example.com",
        height=80,
    )

    asunto_default = f"Análisis Emocional - {datos_personales.get('nombre', 'Participante')}"
    asunto_custom = st.text_input("Asunto", placeholder=asunto_default)

    test_only = st.checkbox("Enviar mail de prueba (sin adjuntos)", value=False)
    mostrar_log = st.checkbox("Mostrar log SMTP detallado", value=False)

    enviar = st.button("Enviar por Email", type="primary", use_container_width=True)

    if not enviar:
        return

    # --- 3) Validaciones básicas ---
    if not emails_destinatarios:
        st.error("Ingresá al menos un destinatario.")
        return

    dests = [e.strip() for e in emails_destinatarios.split(",") if e.strip()]
    if not dests:
        st.error("Campo de destinatarios vacío o inválido.")
        return

    if not test_only and not st.session_state.get("informes_generados"):
        st.warning("No hay informes generados. Activá 'mail de prueba' o generá los informes en la pestaña Reportes.")
        return

    # --- 4) Envío ---
    with st.spinner(f"Enviando correo desde {email_remitente}..."):
        try:
            # IMPORTANTE: usá tu clase real
            sender = EmailSender(
                smtp_server="smtp.gmail.com",
                smtp_port=587,
                sender_email=email_remitente,
                sender_password=email_password,
            )

            # logger a memoria
            log_stream = io.StringIO()
            handler = logging.StreamHandler(log_stream)
            handler.setLevel(logging.INFO)
            sender.logger.addHandler(handler)

            # asunto final
            asunto_final = asunto_custom or asunto_default

            # ====== ARMAR ADJUNTOS ======
            # partimos de lo que ya generaste en Reportes
            arch = dict(st.session_state.get("informes_generados", {}))

            # detectar carpeta base para guardar nuevos txt
            base_dir = None
            for k in ("reporte", "reporte_path", "html", "html_path", "csv", "csv_path"):
                if arch.get(k):
                    base_dir = os.path.dirname(arch[k])
                    break
            if base_dir is None:
                base_dir = "./resultados"

            ts = time.strftime("%Y%m%d_%H%M%S")

            # 1) métricas para el mail
            metrics = _build_email_metrics(results)  # tu helper original

            # 2) normalizar info de la persona
            info_email = {
                "nombre": (datos_personales.get("nombre") or "").strip() or "—",
                "edad": datos_personales.get("edad") or "—",
                "rol": datos_personales.get("rol") or datos_personales.get("rol_usuario") or "—",
                "contexto": datos_personales.get("contexto") or datos_personales.get("contexto_video") or "—",
                "diagnostico": datos_personales.get("diagnostico") or "—",
            }

            # 3) generar TXT de recomendaciones para el mail
            recs_dir = os.path.join(base_dir, "recomendaciones")
            os.makedirs(recs_dir, exist_ok=True)
            recs_path = os.path.join(recs_dir, f"recomendaciones_{ts}.txt")
            with open(recs_path, "w", encoding="utf-8") as f:
                f.write(_build_recommendations_text(results, info_email, metrics))

            # 4) agregar análisis de audio si existe
            audio = results.get("audio", {}) if results else {}
            if isinstance(audio, dict):
                # espectrograma
                if audio.get("spectrogram_png") and os.path.exists(audio["spectrogram_png"]):
                    arch["audio_spectrogram"] = os.path.abspath(audio["spectrogram_png"])
                # mfcc
                if audio.get("mfcc_png") and os.path.exists(audio["mfcc_png"]):
                    arch["audio_mfcc"] = os.path.abspath(audio["mfcc_png"])

                # archivo txt con métricas de audio
                audio_metrics_path = os.path.join(base_dir, f"audio_metrics_{ts}.txt")
                try:
                    with open(audio_metrics_path, "w", encoding="utf-8") as fa:
                        fa.write("=== Audio Metrics ===\n")
                        fa.write(f"Duration (s): {audio.get('duration_s','')}\n")
                        fa.write(f"Sample Rate: {audio.get('sr','')}\n")
                        fa.write(f"Voiced Ratio (VAD): {audio.get('voiced_ratio','')}\n")
                        feats = audio.get("features", {}) or {}
                        fa.write(f"RMS: {feats.get('rms','')}\n")
                        fa.write(f"Tempo (bpm): {feats.get('tempo','')}\n")
                        mfcc = feats.get("mfcc_mean")
                        if mfcc:
                            fa.write(f"MFCC mean: {', '.join(f'{x:.3f}' for x in mfcc)}\n")
                    arch["audio_metrics_txt"] = os.path.abspath(audio_metrics_path)
                except Exception as e:
                    st.warning(f"No pude escribir audio_metrics: {e}")

            # 5) limpiar claves que no querés mandar crudas
            for k in ["reporte", "reporte_path", "html_path", "json_path"]:
                arch.pop(k, None)

            # 6) agregar las recomendaciones nuevas
            arch["recomendaciones"] = os.path.abspath(recs_path)

            # 7) normalizar todas las rutas a absolutas
            final_adjuntos = {}
            for k, v in arch.items():
                if isinstance(v, str):
                    abs_path = os.path.abspath(v)
                    if os.path.exists(abs_path):
                        final_adjuntos[k] = abs_path

            # si es de prueba, no mandamos adjuntos
            if test_only:
                final_adjuntos = {}

            # ====== ENVIAR ======
            exito = sender.enviar_reporte(
                to_list=dests,
                archivos=final_adjuntos,
                info_personal=info_email,
                datos_analisis=metrics,
                asunto=asunto_final,
            )

            # mostrar log si lo pidió
            if mostrar_log:
                st.text_area("Log SMTP", log_stream.getvalue(), height=220)

            # limpiar handler
            sender.logger.removeHandler(handler)

            if exito:
                st.success(f"✅ Email enviado correctamente desde {email_remitente}.")
                st.balloons()
            else:
                st.error("❌ Falló el envío. Revisá el log o las credenciales.")

        except Exception as e:
            st.error(f"Error inesperado: {e}")



def display_session_info(results: Dict, datos_personales: Dict):
    import streamlit as st

    # ---- sacar datos seguros ----
    nombre = datos_personales.get("nombre", "—")
    edad = datos_personales.get("edad", "—")
    diagnostico = datos_personales.get("diagnostico", "—")
    contexto = datos_personales.get("contexto_video") or datos_personales.get("contexto") or "—"

    session_info = results.get("session_info", {}) if results else {}
    session_id = session_info.get("session_id", "—")
    etapas = len(session_info.get("etapas_completadas", []))
    errores = 0
    tiempo = session_info.get("tiempo_procesamiento", "—")

    # ---- estilo propio de esta página ----
    st.markdown("""
    <style>
      .info-wrapper{
        background: radial-gradient(circle at 15% 15%, rgba(13,38,55,0.9) 0%, rgba(6,16,24,0.95) 55%);
        border: 1px solid rgba(79,195,247,0.12);
        border-radius: 24px;
        padding: 26px 30px 22px 30px;
        margin-top: 12px;
        box-shadow: 0 14px 36px rgba(0,0,0,0.28);
      }
      .info-header{
        display:flex;
        gap:14px;
        align-items:center;
        margin-bottom:22px;
      }
      .info-icon{
        width:46px; height:46px;
        background: linear-gradient(150deg,#4fc3f7 0%,#1976d2 100%);
        border-radius:16px;
        display:flex; align-items:center; justify-content:center;
        font-size:22px; color:white;
      }
      .info-title{
        font-size:1.9rem;
        font-weight:800;
        color:#fff;
        line-height:1;
      }
      .info-sub{
        color:rgba(227,242,253,0.58);
        font-size:.78rem;
        margin-top:2px;
      }
      .info-grid{
        display:grid;
        grid-template-columns: 1.05fr 0.95fr;
        gap:22px;
      }
      .info-card{
        background: rgba(255,255,255,0.015);
        border: 1px solid rgba(255,255,255,0.02);
        border-radius: 18px;
        padding: 16px 18px 12px 18px;
      }
      .info-card-title{
        font-weight:700;
        color:#e3f2fd;
        margin-bottom:10px;
        display:flex;
        gap:6px;
        align-items:center;
      }
      .info-pill{
        background: rgba(79,195,247,0.12);
        border:1px solid rgba(79,195,247,0.25);
        border-radius:999px;
        padding:2px 10px 0 10px;
        font-size:.65rem;
        color:#e3f2fd;
        margin-left:auto;
      }
      .info-list{
        list-style:none;
        padding-left:0;
        margin:0;
      }
      .info-item{
        display:flex;
        gap:6px;
        margin-bottom:7px;
      }
      .info-label{
        min-width:120px;
        color:#b3e5fc;
        font-weight:600;
      }
      .info-value{
        color:#fff;
        font-weight:500;
      }
      .status-badge{
        display:inline-flex;
        gap:5px;
        align-items:center;
        background: rgba(76,175,80,0.10);
        border:1px solid rgba(76,175,80,0.40);
        color:#C8E6C9;
        padding:4px 10px 3px 10px;
        border-radius:999px;
        font-size:.7rem;
        margin-bottom:14px;
      }
      @media (max-width: 900px){
        .info-grid{
          grid-template-columns: 1fr;
        }
      }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='info-wrapper'>", unsafe_allow_html=True)

    # ---- título ----
    st.markdown("""
      <div class="info-header">
        <div class="info-icon">ℹ️</div>
        <div>
          <div class="info-title">Información de la Sesión</div>
          <div class="info-sub">Resumen del participante y metadatos técnicos</div>
        </div>
      </div>
    """, unsafe_allow_html=True)

    # badge de estado (si no hubo errores)
    st.markdown("<div class='status-badge'>✅ Sesión procesada sin errores</div>", unsafe_allow_html=True)
    # ---- dos columnas ----
    st.markdown("<div class='info-grid'>", unsafe_allow_html=True)

    # columna 1
    st.markdown(f"""
      <div class="info-card">
        <div class="info-card-title">🧒 Datos del Participante <span class="info-pill">Perfil</span></div>
        <ul class="info-list">
          <li class="info-item">
            <span class="info-label">Nombre:</span>
            <span class="info-value">{nombre}</span>
          </li>
          <li class="info-item">
            <span class="info-label">Edad:</span>
            <span class="info-value">{edad}</span>
          </li>
          <li class="info-item">
            <span class="info-label">Diagnóstico:</span>
            <span class="info-value">{diagnostico}</span>
          </li>
          <li class="info-item">
            <span class="info-label">Contexto video:</span>
            <span class="info-value">{contexto}</span>
          </li>
        </ul>
      </div>
    """, unsafe_allow_html=True)

    # columna 2
    st.markdown(f"""
      <div class="info-card">
        <div class="info-card-title">🛠️ Información Técnica <span class="info-pill">Sistema</span></div>
        <ul class="info-list">
          <li class="info-item">
            <span class="info-label">Session ID:</span>
            <span class="info-value">{session_id}</span>
          </li>
          <li class="info-item">
            <span class="info-label">Etapas:</span>
            <span class="info-value">{etapas}</span>
          </li>
          <li class="info-item">
            <span class="info-label">Errores:</span>
            <span class="info-value">{errores}</span>
          </li>
          <li class="info-item">
            <span class="info-label">Tiempo:</span>
            <span class="info-value">{tiempo}</span>
          </li>
        </ul>
      </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)  # cierre grid

    st.markdown(
        "<p style='margin-top:14px; color:rgba(227,242,253,0.35); font-size:0.7rem;'>Generado automáticamente por el pipeline de análisis. Si algún dato no coincide, revisá la pestaña principal.</p>",
        unsafe_allow_html=True
    )

    st.markdown("</div>", unsafe_allow_html=True)


def display_dashboard_tab(results: dict):
    # ===== Estilos específicos del dashboard =====
    st.markdown("""
    <style>
      .strip {
        background: linear-gradient(90deg,#0d47a1,#1565c0,#26c6da);
        border-radius: 12px;
        padding: 10px 16px;
        color: #E3F2FD;
        font-weight: 700;
        box-shadow: 0 6px 18px rgba(0,0,0,.25);
        margin-bottom: 14px;
      }
      .kpi {
        background: #0b1924;
        border: 1px solid rgba(255,255,255,.06);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 8px 20px rgba(0,0,0,.22);
      }
      .kpi h3 {
        font-size: .95rem; color:#B3E5FC; margin: 0 0 6px 0; font-weight:600;
      }
      .kpi .v {
        font-size: 2rem; color:#FFFFFF; font-weight: 800; line-height: 1.1;
      }
      .chip {
        display:inline-block; background:rgba(79,195,247,.15);
        border:1px solid rgba(79,195,247,.35); color:#9ADCF8;
        padding: 6px 10px; border-radius: 999px; font-weight:700; font-size:.9rem;
      }
      .panel {
        background:#0b1924; border:1px solid rgba(255,255,255,.06); border-radius:14px;
        padding:16px; box-shadow: 0 8px 20px rgba(0,0,0,.22);
      }
      .panel h4 { color:#E3F2FD; margin:0 0 8px 0; }
      .muted { color:#90CAF9; }
    </style>
    """, unsafe_allow_html=True)

    # ===== Extraer métricas con fallback robusto =====
    m = results.get("metrics", {}) or {}
    audio = results.get("audio", {}) or results.get("audio_api", {}) or {}
    emociones = results.get("emociones", []) or []
    alertas = results.get("alertas", []) or []

    frames = m.get("frames_analizados") or results.get("marcos_analizados") or m.get("frames") or 0
    rostros = m.get("rostros_detectados") or results.get("rostros_detectados") or 0
    palabras = (audio.get("words_count") or audio.get("palabras_detectadas") or 0)
    total_emoc = m.get("total_emociones") or results.get("total_emociones") or len(emociones)
    total_alertas = alertas if isinstance(alertas, int) else len(alertas)

    # ===== Faja superior =====
    st.markdown('<div class="strip">📊 Dashboard de Métricas</div>', unsafe_allow_html=True)

    # ===== KPIs =====
    c1, c2, c3, c4, c5 = st.columns([1,1,1,1,1])
    with c1:
        st.markdown('<div class="kpi"><h3>Marcos analizados</h3><div class="v">{}</div></div>'.format(frames), unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi"><h3>Rostros detectados</h3><div class="v">{}</div></div>'.format(rostros), unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="kpi"><h3>Palabras detectadas</h3><div class="v">{}</div></div>'.format(palabras), unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="kpi"><h3>Alertas</h3><div class="v">{}</div></div>'.format(total_alertas), unsafe_allow_html=True)
    with c5:
        st.markdown('<div class="kpi"><h3>Total de emociones</h3><div class="v">{}</div></div>'.format(total_emoc), unsafe_allow_html=True)

    st.markdown("")

    # ===== Layout de contenido =====
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<h4>🧠 Análisis de Emociones Faciales</h4>', unsafe_allow_html=True)
        st.caption("Abrí la tabla detallada para explorar detecciones por frame.")
        with st.expander("Ver tabla detallada"):
            # Reutilizá tu función existente
            display_emotions_analysis(emociones)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<h4>📈 Estadísticas</h4>', unsafe_allow_html=True)

        # Emoción predominante
        predom = "—"
        if emociones:
            # contar por 'label' o 'emocion'
            from collections import Counter
            labels = [ (e.get("label") or e.get("emocion") or "").lower() for e in emociones ]
            predom = Counter(labels).most_common(1)[0][0] if labels and labels[0] != "" else "—"

        st.markdown(f'**Emoción Predominante:** <span class="chip">{predom}</span>', unsafe_allow_html=True)
        st.markdown('<div class="muted" style="margin-top:6px;">Detecciones totales: <b>{}</b></div>'.format(total_emoc), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
def initialize_session_state():
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'informes_generados' not in st.session_state:
        st.session_state.informes_generados = None

def _get_audio(results: dict) -> dict:
    """Devuelve el bloque de audio sin importar si viene como 'audio' o 'audio_api',
    y agrega fallbacks de rutas si hace falta."""
    results = results or {}
    audio = results.get("audio") or results.get("audio_api") or {}

    # Si el pipeline puso datos en otro nivel, intentá levantarlos
    if not audio and isinstance(results, dict):
        for k in ("data", "outputs", "features"):
            v = results.get(k)
            if isinstance(v, dict) and ("audio" in v or "audio_api" in v):
                audio = v.get("audio") or v.get("audio_api") or {}
                break

    # Normalizaciones mínimas para que la UI no se rompa
    audio.setdefault("features", {})
    audio.setdefault("transcript", audio.get("transcripcion") or [])
    return audio


def main():
    load_custom_css()
    initialize_session_state()

    # NUEVO: ahora recibimos run_clicked también
    video_file, nombre, edad, diagnostico, rol, contexto, run_clicked = render_header()

    models_dir = "./models"
    language = "es-AR"
    datos_personales = {"nombre": nombre, "edad": edad, "diagnostico": diagnostico, "contexto_video": contexto}
    configuracion = {"intervalo_analisis_ms": 1000, "umbral_confianza": 0.10, "guardar_frames": True}

    # Disparador principal desde el botón centrado
    if run_clicked:
        if video_file:
            st.session_state.processing = True
            st.session_state.analysis_results = None
        else:
            st.error("Por favor, subí un video antes de continuar.")


    # === Procesamiento del análisis ===
    if st.session_state.processing and video_file:
        temp_dir = os.path.abspath("./videos_temp")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, video_file.name)

        try:
            with open(temp_path, "wb") as f:
                f.write(video_file.getbuffer())

            if not os.path.exists(temp_path):
                st.error("ERROR: Archivo no se guardó correctamente")
                st.stop()

        except Exception as e:
            st.error(f"Error guardando archivo: {e}")
            st.stop()

        # === Loader personalizado ===
        with st.container():
            st.markdown("""
            <style>
            .loader-container {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 50px 0;
                animation: fadeIn 1s ease-in-out;
            }
            .brain {
                font-size: 70px;
                color: #4FC3F7;
                animation: spin 2s linear infinite;
                text-shadow: 0 0 10px rgba(79,195,247,0.7);
            }
            .loader-text {
                margin-top: 20px;
                font-size: 1.3rem;
                font-weight: 600;
                color: #0288D1;
                text-align: center;
                letter-spacing: 0.5px;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(15px); }
                to { opacity: 1; transform: translateY(0); }
            }
            </style>

            <div class="loader-container">
                <div class="brain">🧠</div>
                <div class="loader-text">Procesando análisis emocional...</div>
            </div>
            """, unsafe_allow_html=True)

            try:
                # Inicializar y ejecutar pipeline
                if not st.session_state.pipeline:
                    st.session_state.pipeline = PipelineAnalisisEmocional(models_dir=models_dir)

                resultados = st.session_state.pipeline.ejecutar_pipeline(
                    video_path=temp_path,
                    lang=language,
                    datos_personales=datos_personales,
                    configuracion_personalizada=configuracion
                )

                st.session_state.analysis_results = resultados
                st.session_state.processing = False

                # === Recomendaciones automáticas ===
                audio = resultados.get("audio") or resultados.get("audio_api") or {}
                if audio and not audio.get("error"):
                    if not resultados.get("recomendaciones"):
                        resultados["recomendaciones"] = _recomendaciones_audio(audio)

                    arch = st.session_state.informes_generados or {}
                    if audio.get("spectrogram_png") and os.path.exists(str(audio["spectrogram_png"])):
                        arch["audio_spectrogram"] = audio["spectrogram_png"]
                    if audio.get("mfcc_png") and os.path.exists(str(audio["mfcc_png"])):
                        arch["audio_mfcc"] = audio["mfcc_png"]
                    st.session_state.informes_generados = arch

                # === Final visual de éxito ===
                st.balloons()
                st.markdown("""
                    <div style='text-align:center; margin-top:20px; animation: fadeIn 1s ease-in-out;'>
                        <h3 style='color:#0288D1; font-weight:700;'>✨ Análisis completo ✨</h3>
                        <p style='color:#4FC3F7;'>¡Tus resultados están listos!</p>
                    </div>
                """, unsafe_allow_html=True)
                st.success("Análisis completado con éxito!")

            except Exception as e:
                st.error(f"Error: {str(e)}")
                import traceback
                st.error(traceback.format_exc())
                st.session_state.processing = False

            finally:
                try:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                except:
                    pass

    # === Mostrar resultados y pestañas ===
    if st.session_state.analysis_results:
        results = st.session_state.analysis_results

        if "error" in results:
            st.error(f"Error en análisis: {results['error']}")
        else:
            display_metrics_dashboard(st.session_state.analysis_results)

            
            st.markdown("<style>.stTabs{margin-top:20px;}</style>", unsafe_allow_html=True)
            tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
                "Análisis Emocional",
                "Análisis de Audio",
                "Recomendaciones",
                "Reportes",
                "Email",
                "Información"
            ])

            with tab1:
                display_emotions_analysis(results.get('emociones', []))

            with tab2:
                render_audio_analysis_section(_get_audio(results))

            with tab3:
                display_recommendations(results.get('recomendaciones', []))

            with tab4:
                display_reports_section(results, datos_personales)

            with tab5:
                display_email_section(results, datos_personales)

            with tab6:
                display_session_info(results, datos_personales)

if __name__ == "__main__":
    main()
