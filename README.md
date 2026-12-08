# Cohere Transcribe 2 Nano — FastAPI local test

Minimal local API for uploading an audio file and transcribing it with
`CohereLabs/cohere-transcribe-2.0-nano`.

## Requirements

- Python 3.11+
- 8 GB RAM recommended for a comfortable CPU test (actual use depends on audio length and other processes)
- Internet access on first run to download the model (about 912 MB of weights)

## Windows PowerShell setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands below instead:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Start the API (CPU)

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs

The first startup downloads and loads the model, so it can take a while.

## Test with curl

```bash
curl -X POST "http://127.0.0.1:8000/transcribe" ^
  -F "file=@sample.wav" ^
  -F "language=fr" ^
  -F "transcript_mode=clean" ^
  -F "word_timestamps=false"
```

For automatic language detection, omit `language`. Supported language codes include
`en`, `fr`, and `ar`. For short clips, specify the language when known.

## Word timestamps

```bash
curl -X POST "http://127.0.0.1:8000/transcribe" ^
  -F "file=@sample.wav" ^
  -F "language=fr" ^
  -F "word_timestamps=true"
```

The response includes `chunks` with each word and its start/end time.

## GPU mode (optional)

If your PyTorch installation has CUDA support:

```powershell
$env:DEVICE="cuda"
uvicorn main:app --host 127.0.0.1 --port 8000
```

Install the correct CUDA-enabled PyTorch build for your machine before enabling this.
CPU is the default.

## API

- `GET /` — service information
- `GET /health` — model load status
- `POST /transcribe` — multipart audio upload

Form fields:
- `file` — audio file
- `language` — optional language code (`fr`, `en`, `ar`, etc.); omit for automatic detection
- `transcript_mode` — `verbatim` or `clean`
- `word_timestamps` — `true` or `false`

This is a local testing starter, not a production-hardened service. It currently has no
authentication, upload-size limit, job queue, or concurrent-inference scheduler.
