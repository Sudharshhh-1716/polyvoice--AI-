"""Text-to-Speech package."""

from app.tts.synthesizer import BaseSpeechSynthesizer, SpeechSynthesizer, TextToSpeechError

__all__ = ["BaseSpeechSynthesizer", "SpeechSynthesizer", "TextToSpeechError"]
