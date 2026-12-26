"""WebSocket endpoints for bidirectional real-time phone call communication."""

from __future__ import annotations

import asyncio
import base64
import json
from collections import defaultdict

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.pipeline import SpeechTranslationPipeline
from app.schemas import AudioChunk, VoiceSegment

router = APIRouter(tags=["websocket"])


class CallSessionHub:
    """Tracks active WebSocket participants per call session."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, WebSocket]] = defaultdict(dict)

    def connect(self, session_id: str, speaker_id: str, websocket: WebSocket) -> list[str]:
        self._sessions[session_id][speaker_id] = websocket
        return list(self._sessions[session_id].keys())

    def disconnect(self, session_id: str, speaker_id: str) -> None:
        peers = self._sessions.get(session_id)
        if not peers:
            return
        peers.pop(speaker_id, None)
        if not peers:
            self._sessions.pop(session_id, None)

    def get_peers(self, session_id: str, sender_id: str) -> list[WebSocket]:
        peers = self._sessions.get(session_id, {})
        return [ws for pid, ws in peers.items() if pid != sender_id]

    def get_all(self, session_id: str) -> list[WebSocket]:
        return list(self._sessions.get(session_id, {}).values())


_hub = CallSessionHub()
_pipeline: SpeechTranslationPipeline | None = None


def get_pipeline() -> SpeechTranslationPipeline:
    """Return the shared lazily-initialized SpeechTranslationPipeline."""
    global _pipeline
    if _pipeline is None:
        _pipeline = SpeechTranslationPipeline()
    return _pipeline


async def _handle_segment(
    websocket: WebSocket,
    session_id: str,
    segment: VoiceSegment,
    pipeline: SpeechTranslationPipeline,
) -> None:
    """Process one VAD speech segment in the background and broadcast results."""
    try:
        turn = await asyncio.to_thread(pipeline.process_segment_with_events, segment)
    except Exception as exc:
        print(f"[PolyVoice] pipeline error: {exc}", flush=True)
        try:
            await websocket.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass
        return

    if turn is None:
        return

    print(
        f"[PolyVoice] turn speaker={turn.speaker_id} "
        f"src={turn.source_language} tgt={turn.target_language} "
        f"text={turn.source_text!r} notice={turn.notice!r}",
        flush=True,
    )
    caption_event = {
        "type": "caption",
        "speaker_id": turn.speaker_id,
        "source_language": turn.source_language,
        "target_language": turn.target_language,
        "source_text": turn.source_text,
        "translated_text": turn.translated_text,
        "notice": turn.notice,
    }
    for participant_ws in _hub.get_all(session_id):
        try:
            await participant_ws.send_json(caption_event)
        except Exception:
            pass

    if turn.synthesized is not None:
        for peer_ws in _hub.get_peers(session_id, segment.speaker_id):
            try:
                await peer_ws.send_bytes(turn.synthesized.audio)
            except Exception:
                pass


@router.websocket("/ws/calls/{session_id}")
async def call_stream_endpoint(
    websocket: WebSocket,
    session_id: str,
    speaker_id: str = "participant-1",
    pipeline: SpeechTranslationPipeline = Depends(get_pipeline),
) -> None:
    """Bidirectional WebSocket endpoint for real-time phone call audio & captions."""
    await websocket.accept()
    participants = _hub.connect(session_id, speaker_id, websocket)
    await websocket.send_json(
        {
            "type": "connected",
            "session_id": session_id,
            "speaker_id": speaker_id,
            "participants": participants,
        }
    )

    for peer_ws in _hub.get_peers(session_id, speaker_id):
        try:
            await peer_ws.send_json(
                {
                    "type": "peer_joined",
                    "speaker_id": speaker_id,
                    "participants": participants,
                }
            )
        except Exception:
            pass

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            chunk: AudioChunk | None = None
            if message.get("bytes") is not None:
                chunk = AudioChunk(
                    session_id=session_id,
                    speaker_id=speaker_id,
                    data=message["bytes"],
                )
            elif message.get("text") is not None:
                payload = json.loads(message["text"])
                if payload.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
                    continue
                audio_b64 = payload.get("audio_base64", "")
                if not audio_b64:
                    continue
                chunk = AudioChunk(
                    session_id=session_id,
                    speaker_id=payload.get("speaker_id", speaker_id),
                    data=base64.b64decode(audio_b64),
                    sample_rate_hz=int(payload.get("sample_rate_hz", 16000)),
                    channels=int(payload.get("channels", 1)),
                    timestamp_ms=int(payload.get("timestamp_ms", 0)),
                )

            if chunk is None:
                continue

            try:
                normalized = pipeline.audio_processor.normalize(chunk)
                segments = pipeline.vad.process_chunk(normalized)
            except Exception as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
                continue

            for segment in segments:
                asyncio.create_task(_handle_segment(websocket, session_id, segment, pipeline))
    except WebSocketDisconnect:
        return
    finally:
        _hub.disconnect(session_id, speaker_id)
        for peer_ws in _hub.get_peers(session_id, speaker_id):
            try:
                await peer_ws.send_json({"type": "peer_left", "speaker_id": speaker_id})
            except Exception:
                pass
