# server.py
import os
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware

# tu motor local:
from backend.audio_api import (
    save_uploaded_binary_to_tmp, _ensure_wav_16k_mono, analyze_wav, AUDIO_DIR
)

app = FastAPI(title="EmoKids Audio API")

# CORS abierto (ajusta orígenes si querés restringir)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# Exponer imágenes (spec/mfcc) y json generados
STATIC_ROOT = Path(AUDIO_DIR)
app.mount("/static", StaticFiles(directory=str(STATIC_ROOT)), name="static")

def _to_url(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    return f"/static/{p.name}"

@app.post("/audio/analyze")
async def audio_analyze(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        tmp_in = save_uploaded_binary_to_tmp(raw, file.filename)
        wav = _ensure_wav_16k_mono(tmp_in, Path(tmp_in).stem)
        analysis = analyze_wav(str(wav)).to_json_dict()

        resp = {
            "duration_s": analysis["duration_s"],
            "sr": analysis["sr"],
            "voiced_ratio": analysis["voiced_ratio"],
            "features": analysis.get("features", {}),
            "emotion": analysis.get("emotion", ""),
            "spectrogram_url": _to_url(analysis.get("spectrogram_png")),
            "mfcc_url": _to_url(analysis.get("mfcc_png")),
            # Podés generar recomendaciones server-side si querés:
            "recommendations": [],
        }
        return JSONResponse(resp)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
