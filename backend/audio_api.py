# backend/audio_api.py
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
import json
import uuid
import subprocess
import os

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import webrtcvad

import matplotlib
matplotlib.use("Agg")  # generar PNG sin backend gráfico
import matplotlib.pyplot as plt

# --- Paths base ---
BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "resultados"
AUDIO_DIR = RESULT_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Dataclass de resultados
# =========================
@dataclass
class AudioAnalysis:
    audio_id: str
    wav_path: str
    duration_s: float
    sr: int
    voiced_ratio: float
    features: Dict[str, Any]
    emotion: str
    transcript: List[str]
    spectrogram_png: str
    mfcc_png: Optional[str] = None
    transcript_path: Optional[str] = None

    def to_json_dict(self) -> dict:
        return asdict(self)


# =========================
# Utilidades de Audio
# =========================
def _ensure_wav_16k_mono(input_path: Path, audio_id: str) -> Path:
    """
    Normaliza cualquier entrada a WAV 16k mono usando FFmpeg.
    """
    out = AUDIO_DIR / f"{audio_id}.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ac", "1", "-ar", "16000",
        str(out)
    ]
    # Captura errores de FFmpeg (levanta CalledProcessError si falla)
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def save_uploaded_binary_to_tmp(binary_bytes: bytes, filename: str | None = None) -> Path:
    suffix = Path(filename).suffix if filename else ".bin"
    tmp = AUDIO_DIR / f"upload_{uuid.uuid4().hex}{suffix}"
    with tmp.open("wb") as f:
        f.write(binary_bytes)
    return tmp


def extract_audio_from_video_file(video_path: str) -> Path:
    """
    Extrae audio WAV 16k mono desde un video con FFmpeg.
    Devuelve la ruta del WAV.
    """
    input_path = Path(video_path)
    audio_id = input_path.stem + "_" + uuid.uuid4().hex[:8]
    return _ensure_wav_16k_mono(input_path, audio_id)


# =========================
# STT (Transcripción)
# =========================
def transcribir_wav(wav_path: str) -> List[str]:
    """
    Transcribe el audio a texto (lista de frases) usando faster-whisper si está disponible.
    Requisitos (recomendado):
        pip install faster-whisper
    Si no está instalado o falla, devuelve [] sin romper el pipeline.
    """
    try:
        from faster_whisper import WhisperModel
        # Elegí el tamaño del modelo según performance/calidad: "base", "small"
        model = WhisperModel("small", device="cpu")
        segments, _info = model.transcribe(wav_path, language="es", vad_filter=True)
        out: List[str] = []
        for seg in segments:
            txt = (getattr(seg, "text", "") or "").strip()
            if txt:
                out.append(txt)
        return out
    except Exception:
        # Fallback silencioso: sin STT no se rompe el flujo
        return []


# =========================
# Análisis principal
# =========================
def analyze_wav(wav_path: str) -> AudioAnalysis:
    """
    Analiza un WAV (16k/mono recomendado). Calcula MFCC, RMS, tempo,
    un VAD básico (% de voz), genera PNG de MFCC y Mel-Spectrogram,
    y realiza transcripción (si el backend STT está disponible).
    """
    wav_path = Path(wav_path)
    audio_id = wav_path.stem

    # Carga señal
    y, sr = librosa.load(str(wav_path), sr=None, mono=True)
    duration_s = float(len(y) / sr)

    # --- MFCC (matriz) + PNG ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1).tolist()

    mfcc_png = AUDIO_DIR / f"{audio_id}_mfcc.png"
    plt.figure(figsize=(9, 3))
    librosa.display.specshow(mfcc, x_axis="time")
    plt.colorbar()
    plt.title("MFCC")
    plt.tight_layout()
    plt.savefig(mfcc_png, dpi=150)
    plt.close()

    # --- RMS & Tempo ---
    rms = float(np.mean(librosa.feature.rms(y=y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # --- VAD con webrtcvad ---
    # Garantizamos 16-bit PCM
    tmp_pcm = AUDIO_DIR / f"{audio_id}_16k_tmp.wav"
    sf.write(tmp_pcm, y, sr, subtype="PCM_16")
    raw, _sr = sf.read(tmp_pcm, dtype="int16", always_2d=False)
    raw_bytes = raw.tobytes()

    vad = webrtcvad.Vad(2)  # 0-3: sensibilidad (2 = intermedio)
    frame_ms = 30
    frame_samples = int(sr * frame_ms / 1000)
    frame_bytes = frame_samples * 2  # int16 => 2 bytes
    n_frames = len(raw_bytes) // frame_bytes
    voiced = 0
    for i in range(n_frames):
        start = i * frame_bytes
        end = start + frame_bytes
        frame = raw_bytes[start:end]
        if len(frame) == frame_bytes:
            if vad.is_speech(frame, sr):
                voiced += 1
    voiced_ratio = voiced / max(n_frames, 1)

    # --- Mel-Spectrogram PNG ---
    spec_png = AUDIO_DIR / f"{audio_id}_spec.png"
    plt.figure(figsize=(9, 3))
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel-Spectrogram")
    plt.tight_layout()
    plt.savefig(spec_png, dpi=150)
    plt.close()

    # --- Emoción (placeholder) ---
    emotion = "neutral"

    # --- Transcripción (STT) ---
    transcript = transcribir_wav(str(wav_path))
    transcript_txt: Optional[Path] = AUDIO_DIR / f"{audio_id}_transcript.txt"
    try:
        if transcript:
            with open(transcript_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(transcript))
        else:
            transcript_txt = None
    except Exception:
        transcript_txt = None

    # --- Empaquetado final ---
    analysis = AudioAnalysis(
        audio_id=audio_id,
        wav_path=str(wav_path),
        duration_s=duration_s,
        sr=sr,
        voiced_ratio=float(voiced_ratio),
        features={"mfcc_mean": mfcc_mean, "rms": rms, "tempo": float(tempo)},
        emotion=emotion,
        transcript=transcript,
        spectrogram_png=str(spec_png),
        mfcc_png=str(mfcc_png),
        transcript_path=str(transcript_txt) if transcript_txt else None,
    )

    # Persistimos JSON auxiliar (opcional para otros módulos)
    out_json = AUDIO_DIR / f"{audio_id}_metrics.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(analysis.to_json_dict(), f, ensure_ascii=False, indent=2)

    return analysis


def extract_and_analyze_from_video(video_path: str) -> AudioAnalysis:
    """
    Pipeline completo: extrae audio de un video y realiza el análisis.
    """
    wav = extract_audio_from_video_file(video_path)
    return analyze_wav(str(wav))
