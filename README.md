# PolyVoice AI

**PolyVoice AI** is an intelligent, bidirectional multilingual speech translation system designed so two people speaking different languages can communicate naturally over calls—without mandatory manual language selection.

> **Project Status:** Core backend pipeline implemented (`AudioProcessor`, `VoiceActivityDetector`, `LanguageIdentifier`, `SpeechRecognizer`, `ConversationContextManager`, `Translator`, `SpeechSynthesizer`, `SpeechTranslationPipeline`, `/api/v1/language/detect`, and `/ws/calls/{session_id}`). Cloud telephony bridge (`/telephony/webhook`) and Flutter client remain future stages.

---

## Why PolyVoice AI? (Gap Analysis vs. Existing Apps)

| Gap in Existing Apps (Google Translate, Microsoft Translator, etc.) | How PolyVoice AI Solves It |
| --- | --- |
| **Mandatory manual language selection** before speaking | Automatic spoken-language identification (`faster-whisper`) per utterance |
| **Poor Tamil–English (Tanglish) code-switching** | Leaves ASR decoding open for mixed-language speech and preserves code-switching in context-aware translation |
| **No dynamic mid-call language switching** | `ConversationContextManager` updates each speaker's active language on every turn |
| **Single-device pass-the-phone UX** | True remote bidirectional WebSocket call rooms with shareable call links, live bilingual captions, and audio routing |
| **Context-blind sentence translation** | Passes recent `ConversationTurn` history to maintain conversational continuity |

---

## Core Objectives & Requirements

1. **No Mandatory Manual Language Selection:** Participants can start speaking immediately; the system infers and tracks each participant's spoken language automatically.
2. **Automatic Spoken-Language Identification (LID):** Detects the active language per utterance/window.
3. **Dynamic Language Switching:** Adapts seamlessly if a speaker switches languages mid-conversation.
4. **Tamil–English Code-Switching Support:** Designed to handle mixed Tamil and English speech within the same utterance or turn.
5. **Context-Aware Translation:** Maintains conversation history and participant state to resolve pronouns, domain terms, and conversational continuity.
6. **Bidirectional Real-Time Speech Translation:** Streams audio in both directions over WebSockets with low-latency turn handling.
7. **Future Cellular Call Integration:** Architected for future integration with a cloud telephony bridge (e.g., SIP/WebRTC/Twilio/Media Streams).

---

## High-Level Architecture

```text
Participant A Audio ──► [Audio Processing] ──► [VAD] ──► [LID] ──► [ASR]
                                                                     │
                                                                     ▼
Participant B Audio ◄── [TTS] ◄── [Translation] ◄── [Conversation Context]
```

*(Symmetric pipeline runs in reverse for Participant B -> Participant A.)*

### Backend Directory Structure

```text
PolyVoice-AI/
├── README.md
├── .gitignore
├── .env.example
└── backend/
    ├── Dockerfile
    ├── pyproject.toml
    ├── requirements.txt
    ├── requirements-dev.txt
    ├── app/
    │   ├── __init__.py
    │   ├── main.py                 # FastAPI application entrypoint
    │   ├── config.py               # Environment & runtime configuration
    │   ├── schemas.py              # Shared Pydantic/dataclass contracts
    │   ├── pipeline.py             # Bidirectional orchestration interface
    │   ├── audio/                  # Audio framing, resampling, normalization
    │   ├── vad/                    # Voice Activity Detection
    │   ├── lid/                    # Spoken Language Identification
    │   ├── asr/                    # Automatic Speech Recognition (incl. code-switching)
    │   ├── translation/            # Context-aware translation
    │   ├── tts/                    # Text-to-Speech synthesis
    │   ├── context/                # Conversation history & speaker language state
    │   └── api/                    # FastAPI HTTP & WebSocket routes
    │       ├── router.py
    │       └── routes/
    │           ├── health.py
    │           ├── language.py
    │           ├── ws.py
    │           └── telephony.py
    │   └── static/
    │       └── index.html          # Built-in Web UI served at GET /
    └── tests/
        ├── conftest.py
        ├── test_language_identification.py
        ├── test_pipeline.py
        └── test_setup.py
└── mobile/                         # Flutter Android client starter
    ├── pubspec.yaml
    └── lib/main.dart
```

---

## Technology Stack

- **Backend:** Python 3.13, FastAPI, WebSockets
- **ML / Inference:** PyTorch (introduced selectively in later stages)
- **Future Mobile Client:** Flutter (Android)
- **Future Telephony:** Cloud telephony media bridge

### Development Hardware Considerations

Target development machine: **Dell Vostro 3590** (Intel Core i5-10210U, 8 GB RAM, Windows).
Because RAM is 8 GB and there is no high-VRAM CUDA GPU:
- Modules are decoupled behind clean interfaces so lightweight/quantized CPU models or remote inference endpoints can be swapped without changing the pipeline.
- Heavy model weights are excluded from this repository and will only be introduced incrementally with explicit memory budgets.

---

## Development Stages

1. **Stage 1 — Initial Project Setup (Current):**
   - Modular backend package layout, configuration, schemas, API route placeholders, and architecture documentation.
2. **Stage 2 — Audio & VAD Pipeline:**
   - PCM/WebSocket audio framing, resampling (16 kHz mono), and lightweight Voice Activity Detection.
3. **Stage 3 — Language Identification & ASR (with Tamil–English Code-Switching):**
   - Automatic LID, dynamic switching detection, and speech recognition.
4. **Stage 4 — Context-Aware Translation & TTS:**
   - Conversation context manager, translation module, and speech synthesis back to audio frames.
5. **Stage 5 — Bidirectional Real-Time Streaming & Flutter Client:**
   - Full-duplex WebSocket call sessions and Flutter Android app integration.
6. **Stage 6 — Cloud Telephony Bridge:**
   - PSTN/cellular call bridging via cloud telephony webhooks and media streams.

---

## Local Verification & Usage (Windows PowerShell)

```powershell
cd d:\PolyVoice-AI\backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest -v
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000/** in your browser for the built-in **PolyVoice AI Web UI** (audio upload/mic language detection + live WebSocket call room), or **http://127.0.0.1:8000/docs** for Swagger UI.

### Automatic Language Identification Endpoint

Once the server is running, upload an audio file (`.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`, `.webm`) without specifying any language:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/language/detect" -F "file=@sample.wav"
```

> **Note:** The `faster-whisper` `tiny` model (~75 MB) is loaded lazily on the first `/api/v1/language/detect` request, not at server startup.

---

## Publishing for Real Users (Production Deployment)

1. **Deploy Backend with HTTPS / WSS (Required for browser & mobile mic access):**
   - Use `backend/Dockerfile` on **Render**, **Railway**, **Fly.io**, **Google Cloud Run**, or a VPS with HTTPS.
   - Set environment variables: `TRANSLATION_API_URL`, `TRANSLATION_API_KEY`, `TRANSLATION_MODEL`, and `CORS_ORIGINS`.
   - Real users simply open your public `https://your-domain.com/` URL, enter their name, generate a call code, and share the invite link.

2. **Publish Android App (Flutter):**
   ```powershell
   cd d:\PolyVoice-AI\mobile
   flutter pub get
   flutter build appbundle --release --dart-define=POLYVOICE_API_URL=https://your-domain.com
   ```
   Upload the generated `.aab` to Google Play Console.

