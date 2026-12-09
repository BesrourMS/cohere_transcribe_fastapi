import os
import tempfile
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_ID = os.getenv(
    "MODEL_ID",
    "CohereLabs/cohere-transcribe-2.0-nano"
)

# CPU by default
DEVICE = os.getenv("DEVICE", "cpu").lower()

MAX_UPLOAD_SIZE = 100 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".flac",
    ".ogg", ".opus", ".webm", ".mp4"
}

# Global references, initialized only during startup
processor = None
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor, model

    logger.info("Loading model: %s", MODEL_ID)

    if DEVICE not in ("cpu", "cuda"):
        raise RuntimeError("DEVICE must be cpu or cuda.")

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        local_files_only=True,
    )

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        local_files_only=True,
    ).to(DEVICE)

    model.eval()

    logger.info("Model loaded successfully on %s", DEVICE)

    yield

    logger.info("Shutting down model")

    del model
    del processor

    model = None
    processor = None


app = FastAPI(
    title="Cohere Transcribe 2 Nano API",
    description="Speech-to-text API powered by Cohere Transcribe 2 Nano.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root():
    return {
        "name": "Cohere Transcribe 2 Nano API",
        "model": MODEL_ID,
        "device": DEVICE,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "loading",
        "model": MODEL_ID,
        "device": DEVICE,
    }


def run_transcription(
    audio_path: str,
    language: str | None,
    transcript_mode: Literal["verbatim", "clean"],
    word_timestamps: bool,
):
    if processor is None or model is None:
        raise RuntimeError("Model is not loaded.")

    inputs = processor.apply_transcription_request(
        audio_path,
        language=language,
        transcript_mode=transcript_mode,
    )

    inputs = {
        key: value.to(model.device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        if word_timestamps:
            outputs = model.generate(
                **inputs,
                return_alignment_logits=True,
            )
            sequences = outputs.sequences
        else:
            sequences = model.generate(**inputs)

    transcript = processor.decode(
        sequences,
        skip_special_tokens=True,
    )[0]

    result = {"text": transcript}

    if word_timestamps:
        aligned = processor.align_word_timestamps(
            [transcript],
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )

        result["chunks"] = aligned[0].get("chunks", [])
        result["unaligned_words"] = aligned[0].get(
            "unaligned_words", []
        )

    return result


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    transcript_mode: Literal["verbatim", "clean"] = Form(
        default="verbatim"
    ),
    word_timestamps: bool = Form(default=False),
):
    suffix = Path(file.filename or "audio.wav").suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio extension: {suffix}"
        )

    temp_path = None
    total_size = 0

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp_path = temp.name

            while chunk := await file.read(1024 * 1024):
                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Audio file exceeds 100 MB."
                    )

                temp.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty audio file."
            )

        result = await run_in_threadpool(
            run_transcription,
            temp_path,
            language,
            transcript_mode,
            word_timestamps,
        )

        result.update({
            "filename": file.filename,
            "language_requested": language or "auto",
            "transcript_mode": transcript_mode,
            "word_timestamps": word_timestamps,
        })

        return result

    except HTTPException:
        raise

    except Exception:
        logger.exception("Transcription failed")

        raise HTTPException(
            status_code=500,
            detail="Transcription failed. Check server logs."
        )

    finally:
        await file.close()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=5012,
        reload=False,
        log_level="info",
    )
