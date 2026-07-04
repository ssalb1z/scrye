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


class VideoWindow(BaseModel):
    frame_paths: list[str]
    window: TimeSpan


class EmbedVideoRequest(BaseModel):
    # One entry per window; each window's frames are mean-pooled into one vector.
    items: list[VideoWindow]


class EmbedAudioRequest(BaseModel):
    # One wav path per window.
    wav_paths: list[str]


class TranscribeRequest(BaseModel):
    wav_path: str


@app.get("/health")
def health() -> dict:
    detail = models.loaded_detail()
    return {
        "ok": True,
        "models_loaded": all(detail.values()),
        "detail": detail,
        "models": models.model_ids(),
    }


@app.post("/embed/text")
def embed_text(req: EmbedTextRequest) -> dict:
    try:
        vecs = models.embed_text(req.encoder, req.texts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return models.pack_matrix(models.l2_normalize(vecs))


@app.post("/embed/video")
def embed_video(req: EmbedVideoRequest) -> dict:
    if not req.items:
        raise HTTPException(status_code=400, detail="no windows provided")
    windows = [it.frame_paths for it in req.items]
    vecs = models.get_siglip().embed_image_batch(windows)
    return models.pack_matrix(vecs)  # already L2-normalized per window


@app.post("/embed/audio")
def embed_audio(req: EmbedAudioRequest) -> dict:
    if not req.wav_paths:
        raise HTTPException(status_code=400, detail="no wav_paths provided")
    vecs = models.get_clap().embed_audio_batch(req.wav_paths)
    return models.pack_matrix(models.l2_normalize(vecs))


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
