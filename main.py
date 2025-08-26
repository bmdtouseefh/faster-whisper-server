from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from typing import List, Optional
import tempfile
import shutil
import os

MODEL_NAME = "tiny.en" # small.en, tiny.en
DEVICE = "cpu"           
COMPUTE_TYPE = "int8"  

model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE, "compute_type": COMPUTE_TYPE}

@app.post("/transcribe")
def transcribe_audio(
    file: UploadFile = File(...),
    vad_filter: bool = True,
    beam_size: int = 1,
    temperature: float = 0.0,
):
    """
    Upload an audio/video file and get transcription.
    Returns the full text plus segment timings.
    """
        # Minimal content-type guard (many browsers send audio/* or video/*)
    if not (file.content_type.startswith("audio/") or file.content_type.startswith("video/")):
        # still allow unknown types because some clients don’t set it correctly
        pass

    # Save to a temporary file (FasterWhisper expects a filepath)
    try:
        suffix = os.path.splitext(file.filename or "audio")[-1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not read uploaded file: {e}")

    try:
        segments, info = model.transcribe(
            tmp_path,
            vad_filter=vad_filter,
            beam_size=beam_size,
            temperature=temperature,
        )

        text_chunks: List[str] = []
        out_segments = []
        for i, seg in enumerate(segments):
            # seg has: id, start, end, text, avg_logprob, no_speech_prob, words (if word_timestamps=True)
            text_chunks.append(seg.text)
            out_segments.append({
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "avg_logprob": getattr(seg, "avg_logprob", None),
                "no_speech_prob": getattr(seg, "no_speech_prob", None),
            })

        result = {
            "text": "".join(text_chunks).strip(),
            "segments": out_segments,
            "info": {
                "language": getattr(info, "language", None),
                "language_probability": getattr(info, "language_probability", None),
                "duration": getattr(info, "duration", None),
            },
            "model": MODEL_NAME,
        }
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    finally:
        # Clean temp file
        try:
            os.remove(tmp_path)
        except Exception:
            pass 

