"""Optional 'my voice' cloning mode — honest trade-offs.

Near-complete cloning (same timbre AND manner) needs a heavy local
model. Evaluated options for Linux CPU:
- OpenVoice: tone-colour conversion over a base TTS voice; ~1-2 GB,
  seconds per sentence on CPU. Preserves timbre well, manner partly.
- XTTS-v2: multilingual (en/fr), ~1.8 GB model, slower on CPU
  (often >5 s/sentence), strong timbre + prosody from a short sample.
Both conflict with the <=1 s / any-computer goal, so cloning is an
OPTIONAL mode (--voice clone); Piper stays the fast default.

This module is the integration point: it checks for an installed
engine + the user's own voice sample and fails loudly with setup
instructions instead of faking a clone. It is NOT claimed tested
with Mustafa's voice until his clean 1-minute sample arrives.
Consent rule: clone only your own voice; tell interlocutors the
translation is automated.
"""
from pathlib import Path

from .engines import EngineUnavailable

SAMPLE_PATH = Path.home() / ".local/share/lvt/my-voice-sample.wav"


class VoiceCloneTTS:
    sample_rate = 24000

    def __init__(self, models_dir, target_lang="en", sample=SAMPLE_PATH):
        self.target_lang = target_lang
        self.sample = Path(sample)
        if not self.sample.exists():
            raise EngineUnavailable(
                f"voice sample missing: record ~1 minute of your own "
                f"voice (quiet room) to {self.sample} — see README "
                f"'My voice' section")
        self._engine = self._load_engine(Path(models_dir))

    def _load_engine(self, models_dir):
        try:
            from TTS.api import TTS  # Coqui XTTS-v2
            return ("xtts", TTS("tts_models/multilingual/multi-dataset/"
                                "xtts_v2"))
        except Exception:
            pass
        try:
            import openvoice  # noqa: F401
            raise EngineUnavailable(
                "OpenVoice found but converter checkpoints not wired; "
                "see README 'My voice'")
        except ImportError:
            pass
        raise EngineUnavailable(
            "no cloning engine installed. Optional install (heavy, "
            "~2 GB, slow on CPU): pip install TTS  (XTTS-v2). "
            "Piper fast voice remains the default.")

    def stream_pcm(self, text):
        kind, engine = self._engine
        if kind == "xtts":
            import tempfile
            from . import audio
            with tempfile.NamedTemporaryFile(suffix=".wav",
                                             delete=False) as f:
                path = f.name
            engine.tts_to_file(
                text=text, speaker_wav=str(self.sample),
                language=self.target_lang, file_path=path)
            pcm, rate = audio.read_wav(path)
            self.sample_rate = rate
            yield pcm, rate

    def synthesize(self, text, out_wav):
        from . import audio
        chunks = list(self.stream_pcm(text))
        pcm = b"".join(c for c, _ in chunks)
        rate = chunks[0][1] if chunks else self.sample_rate
        audio.write_wav(out_wav, pcm, rate)
        return Path(out_wav)
