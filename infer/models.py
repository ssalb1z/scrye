"""Model loading and embedding for the video-indexer inference service.

Four model families, all **lazy-loaded on first use** so the server can start
(and serve `/health` + whatever is installed) even while one model is still
downloading:

  - SigLIP  -> per-frame image embeddings (video channel) + text, shared space
  - CLAP    -> audio-event embeddings (audio channel) + text, shared space
  - bge     -> transcript text embeddings (speech channel)
  - Whisper -> transcription

The three channels live in *different* embedding spaces; that's fine because
fusion is score-level and per-channel z-normalized (DESIGN.md §4). A text query
is therefore embedded once per channel (SigLIP-text, CLAP-text, bge).

All returned vectors are L2-normalized so the Rust side can treat cosine
similarity as a plain dot product.
"""

from __future__ import annotations

import base64
import threading
from typing import Sequence

import numpy as np

# ---- shared state -----------------------------------------------------------

_LOCK = threading.Lock()
_DEVICE: str | None = None
_SIGLIP = None
_CLAP = None
_BGE = None
_WHISPER = None

# Checkpoints (recorded in the index so a search can verify compatibility).
SIGLIP_CKPT = "google/siglip-base-patch16-224"
CLAP_CKPT = "laion/clap-htsat-unfused"
BGE_CKPT = "BAAI/bge-small-en-v1.5"
WHISPER_SIZE = "small"

CLAP_SAMPLE_RATE = 48000  # CLAP expects 48 kHz mono


def device() -> str:
    """Pick the best available torch device once."""
    global _DEVICE
    if _DEVICE is None:
        import torch

        if torch.backends.mps.is_available():
            _DEVICE = "mps"
        elif torch.cuda.is_available():
            _DEVICE = "cuda"
        else:
            _DEVICE = "cpu"
    return _DEVICE


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norm, 1e-12, None)


def pack_matrix(v: np.ndarray) -> dict:
    """Pack a vector/matrix as a base64 little-endian f32 blob + shape.

    The wire protocol (DESIGN.md §7) returns vectors packed rather than as JSON
    float arrays — for a long build that's thousands of 512/768-d vectors, and
    base64'd little-endian f32 is ~3-4x smaller and far cheaper to parse than
    JSON numbers. A 1-D input is returned as a `[1, D]` matrix so the Rust side
    always decodes a 2-D shape.
    """
    m = np.ascontiguousarray(np.atleast_2d(np.asarray(v, dtype="<f4")))
    return {
        "shape": [int(m.shape[0]), int(m.shape[1])],
        "dtype": "f32",
        "data": base64.b64encode(m.tobytes()).decode("ascii"),
    }


def _pooled(out):
    """Extract the embedding tensor. transformers 5.x `get_*_features` may
    return a pooled-output object rather than a bare tensor."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out


# ---- SigLIP (video frames + text) -------------------------------------------


class Siglip:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.model = AutoModel.from_pretrained(SIGLIP_CKPT).to(device()).eval()
        self.processor = AutoProcessor.from_pretrained(SIGLIP_CKPT)

    def embed_image(self, frame_paths: Sequence[str]) -> np.ndarray:
        """Embed frames and mean-pool into one window-level vector."""
        return self.embed_image_batch([frame_paths])[0]

    def embed_image_batch(self, windows: Sequence[Sequence[str]]) -> np.ndarray:
        """Embed several windows at once, mean-pooling each window's frames.

        Frames across all windows are embedded in a single forward pass (the
        expensive part), then pooled back per window. Returns `[n_windows, D]`,
        L2-normalized. Empty windows are skipped when flattening and filled with
        a zero row (a window with no frames carries no visual evidence)."""
        from PIL import Image

        if not windows:
            return np.zeros((0, 0), dtype=np.float32)
        # Flatten frames, remembering which window each belongs to.
        paths: list[str] = []
        owner: list[int] = []
        for wi, frame_paths in enumerate(windows):
            for p in frame_paths:
                paths.append(p)
                owner.append(wi)
        if not paths:
            raise ValueError("no frames to embed across any window")

        images = [Image.open(p).convert("RGB") for p in paths]
        inputs = self.processor(images=images, return_tensors="pt").to(device())
        with self._torch.no_grad():
            feats = _pooled(self.model.get_image_features(**inputs))  # [N, D]
        feats = l2_normalize(feats.float().cpu().numpy())  # normalize per frame
        dim = feats.shape[1]

        out = np.zeros((len(windows), dim), dtype=np.float32)
        for wi in range(len(windows)):
            rows = feats[[k for k, o in enumerate(owner) if o == wi]]
            if len(rows):
                out[wi] = rows.mean(axis=0)  # pooled; re-normalized below
        return l2_normalize(out)

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        # SigLIP's processor requires padding to a fixed max length (64).
        inputs = self.processor(
            text=list(texts),
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device())
        with self._torch.no_grad():
            feats = _pooled(self.model.get_text_features(**inputs))
        return feats.float().cpu().numpy()


def get_siglip() -> Siglip:
    global _SIGLIP
    with _LOCK:
        if _SIGLIP is None:
            _SIGLIP = Siglip()
    return _SIGLIP


# ---- CLAP (audio events + text) ---------------------------------------------


class Clap:
    def __init__(self) -> None:
        import torch
        from transformers import ClapModel, ClapProcessor

        self._torch = torch
        self.model = ClapModel.from_pretrained(CLAP_CKPT).to(device()).eval()
        self.processor = ClapProcessor.from_pretrained(CLAP_CKPT)

    def _load_mono_48k(self, wav_path: str) -> np.ndarray:
        import soundfile as sf
        import torchaudio

        wav, sr = sf.read(wav_path, dtype="float32")
        if wav.ndim > 1:  # to mono
            wav = wav.mean(axis=1)
        if sr != CLAP_SAMPLE_RATE and len(wav) > 0:
            t = self._torch.from_numpy(wav)
            t = torchaudio.functional.resample(t, sr, CLAP_SAMPLE_RATE)
            wav = t.numpy()
        # CLAP's feature extractor divides by len(waveform), so empty/very short
        # audio (a silent region, or a window past the end of the audio track)
        # crashes it. Pad with silence to >= 1s — a silent window embeds as
        # "silence", which is the right semantics.
        min_len = CLAP_SAMPLE_RATE
        if len(wav) < min_len:
            pad = np.zeros(min_len - len(wav), dtype="float32")
            wav = np.concatenate([wav, pad]) if len(wav) else pad
        return wav

    def embed_audio(self, wav_path: str) -> np.ndarray:
        return self.embed_audio_batch([wav_path])[0]

    def embed_audio_batch(self, wav_paths: Sequence[str]) -> np.ndarray:
        """Embed several window wavs in one forward pass. Returns `[N, D]`."""
        if not wav_paths:
            return np.zeros((0, 0), dtype=np.float32)
        wavs = [self._load_mono_48k(p) for p in wav_paths]
        inputs = self.processor(
            audio=wavs, sampling_rate=CLAP_SAMPLE_RATE, return_tensors="pt"
        ).to(device())
        with self._torch.no_grad():
            vecs = _pooled(self.model.get_audio_features(**inputs))  # [N, D]
        return vecs.float().cpu().numpy()

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        inputs = self.processor(text=list(texts), padding=True, return_tensors="pt").to(
            device()
        )
        with self._torch.no_grad():
            feats = _pooled(self.model.get_text_features(**inputs))
        return feats.float().cpu().numpy()


def get_clap() -> Clap:
    global _CLAP
    with _LOCK:
        if _CLAP is None:
            _CLAP = Clap()
    return _CLAP


# ---- bge (transcript text) --------------------------------------------------


class Bge:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(BGE_CKPT, device=device())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True)


def get_bge() -> Bge:
    global _BGE
    with _LOCK:
        if _BGE is None:
            _BGE = Bge()
    return _BGE


# ---- Whisper (transcription) ------------------------------------------------


class Whisper:
    def __init__(self) -> None:
        from faster_whisper import WhisperModel

        # faster-whisper runs on CTranslate2, which has no MPS backend; CPU int8
        # is the practical choice on Apple Silicon and plenty fast at "small".
        self.model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")

    def transcribe(self, wav_path: str) -> list[dict]:
        segments, _info = self.model.transcribe(
            wav_path, vad_filter=True, word_timestamps=True
        )
        out: list[dict] = []
        for seg in segments:
            words = [
                {"start": w.start, "end": w.end, "text": w.word}
                for w in (seg.words or [])
            ]
            out.append(
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text.strip(),
                    "words": words,
                }
            )
        return out


def get_whisper() -> Whisper:
    global _WHISPER
    with _LOCK:
        if _WHISPER is None:
            _WHISPER = Whisper()
    return _WHISPER


# ---- dispatch helpers -------------------------------------------------------


def embed_text(encoder: str, texts: Sequence[str]) -> np.ndarray:
    """Route a text query to the right channel's text encoder."""
    if encoder == "siglip_text":
        return get_siglip().embed_text(texts)
    if encoder == "clap_text":
        return get_clap().embed_text(texts)
    if encoder == "bge":
        return get_bge().embed(texts)
    raise ValueError(f"unknown text encoder: {encoder!r}")


def loaded_detail() -> dict:
    return {
        "siglip": _SIGLIP is not None,
        "clap": _CLAP is not None,
        "bge": _BGE is not None,
        "whisper": _WHISPER is not None,
    }


def model_ids() -> dict:
    """The checkpoints this service embeds with, by channel. Recorded in an
    index at build time and re-checked at search time so a query can't be run
    against vectors from a different model (silent garbage otherwise)."""
    return {
        "video": SIGLIP_CKPT,
        "audio": CLAP_CKPT,
        "speech": BGE_CKPT,
        "whisper": WHISPER_SIZE,
    }
