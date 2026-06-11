"""FastAPI inference service — the Rust ↔ Python boundary (DESIGN.md §7).

Rust extracts clips/audio with ffmpeg and passes *file paths*; this service
reads them, runs the models, and returns vectors. Run with:

    python server.py --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import models

app = FastAPI(title="vindex inference service")


class TimeSpan(BaseModel):
    start: float
    end: float


class EmbedTextRequest(BaseModel):
    texts: list[str]
    encoder: str  # "siglip_text" | "clap_text" | "bge"


class EmbedVideoRequest(BaseModel):
    frame_paths: list[str]
    window: TimeSpan


class EmbedAudioRequest(BaseModel):
    wav_path: str


class TranscribeRequest(BaseModel):
    wav_path: str


@app.get("/health")
def health() -> dict:
    detail = models.loaded_detail()
    return {
        "ok": True,
        "models_loaded": all(detail.values()),
        "detail": detail,
    }


@app.post("/embed/text")
def embed_text(req: EmbedTextRequest) -> dict:
    try:
        vecs = models.embed_text(req.encoder, req.texts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"vecs": models.l2_normalize(vecs).tolist()}


@app.post("/embed/video")
def embed_video(req: EmbedVideoRequest) -> dict:
    if not req.frame_paths:
        raise HTTPException(status_code=400, detail="no frame_paths provided")
    vec = models.get_siglip().embed_image(req.frame_paths)
    return {"vec": models.l2_normalize(vec).tolist()}


@app.post("/embed/audio")
def embed_audio(req: EmbedAudioRequest) -> dict:
    vec = models.get_clap().embed_audio(req.wav_path)
    return {"vec": models.l2_normalize(vec).tolist()}


@app.post("/transcribe")
def transcribe(req: TranscribeRequest) -> dict:
    return {"segments": models.get_whisper().transcribe(req.wav_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="vindex inference service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
