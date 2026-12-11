"""Synthesize two-voice Vietnamese demo conversations with TTS.

    python -m scripts.make_demo_audio --n 4                 # local, offline after model download
    python -m scripts.make_demo_audio --n 4 --engine edge   # opt-in: Microsoft Edge online TTS

Engines
  mms   facebook/mms-tts-vie (VITS, runs locally, CC-BY-NC-4.0 weights). It has a
        single voice, so the customer voice is the same model pitch-shifted down
        and spoken a little faster: two clearly different but synthetic voices.
  edge  vi-VN-HoaiMyNeural (agent) and vi-VN-NamMinhNeural (customer) through the
        `edge-tts` package (`pip install edge-tts`). Sends the conversation TEXT
        to Microsoft's online service; no recordings are uploaded.

For each conversation, writes to <out>/<id>/:
  agent.wav, customer.wav  isolated tracks (same length, silence while the other talks)
  stereo.wav               channel 0 = agent, channel 1 = customer
  mix.wav                  mono mix (what the diarization pipeline sees)
  labels.json              reference segments; the same format accepted for user-labeled audio
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

from src.audio import SAMPLE_RATE, resample, write_wav
from src.data import load_split

DEMO_DIR = Path("data/demo_audio")
EDGE_VOICES = {"agent": "vi-VN-HoaiMyNeural", "customer": "vi-VN-NamMinhNeural"}
MMS_MODEL = "facebook/mms-tts-vie"
MMS_CUSTOMER_PITCH_STEPS = -4
MMS_CUSTOMER_RATE = 1.1


class MmsVoices:
    def __init__(self, seed: int):
        import torch
        from transformers import AutoTokenizer, VitsModel

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(MMS_MODEL)
        self._model = VitsModel.from_pretrained(MMS_MODEL).eval()
        self._seed = seed

    def speak(self, text: str, role: str) -> np.ndarray:
        torch = self._torch
        from torchaudio.functional import pitch_shift

        torch.manual_seed(self._seed)
        self._model.speaking_rate = MMS_CUSTOMER_RATE if role == "customer" else 1.0
        inputs = self._tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            wave = self._model(**inputs).waveform[0]
        rate = self._model.config.sampling_rate
        if role == "customer":
            wave = pitch_shift(wave.unsqueeze(0), rate, MMS_CUSTOMER_PITCH_STEPS)[0]
        return resample(wave.numpy(), rate)


class EdgeVoices:
    def __init__(self, seed: int):
        try:
            import edge_tts
        except ImportError:
            sys.exit("--engine edge needs the optional package: pip install edge-tts")
        self._edge_tts = edge_tts

    def speak(self, text: str, role: str) -> np.ndarray:
        import soundfile as sf

        async def synthesize() -> bytes:
            chunks = []
            async for chunk in self._edge_tts.Communicate(text, EDGE_VOICES[role]).stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        samples, rate = sf.read(io.BytesIO(asyncio.run(synthesize())), dtype="float32", always_2d=True)
        return resample(samples.mean(axis=1), rate)


ENGINES = {"mms": MmsVoices, "edge": EdgeVoices}


def render_conversation(conversation: dict, voices, rng: random.Random) -> tuple[dict, list[dict]]:
    """Place turns one after another with short pauses; return tracks and reference segments."""
    pieces: list[tuple[str, int, np.ndarray]] = []
    cursor = int(0.3 * SAMPLE_RATE)
    segments = []
    for turn in conversation["turns"]:
        wave = voices.speak(turn["text"], turn["role"])
        wave = 0.8 * wave / max(float(np.abs(wave).max()), 1e-6)
        pieces.append((turn["role"], cursor, wave))
        segments.append(
            {
                "start": round(cursor / SAMPLE_RATE, 3),
                "end": round((cursor + len(wave)) / SAMPLE_RATE, 3),
                "speaker": turn["role"],
                "text": turn["text"],
            }
        )
        cursor += len(wave) + int(rng.uniform(0.35, 0.7) * SAMPLE_RATE)
    tracks = {role: np.zeros(cursor, dtype=np.float32) for role in ("agent", "customer")}
    for role, offset, wave in pieces:
        tracks[role][offset : offset + len(wave)] = wave
    return tracks, segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=4, help="number of conversations to synthesize")
    parser.add_argument("--source", default="eval_handwritten", help="eval_handwritten, test, val or train")
    parser.add_argument("--engine", choices=sorted(ENGINES), default="mms")
    parser.add_argument("--out", default=str(DEMO_DIR))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    conversations = load_split(args.source)[: args.n]
    voices = ENGINES[args.engine](args.seed)
    rng = random.Random(args.seed)
    written = 0
    for conversation in conversations:
        folder = Path(args.out) / conversation["id"]
        try:
            tracks, segments = render_conversation(conversation, voices, rng)
        except Exception as error:  # one failed TTS request should not stop the batch
            print(f"{conversation['id']}: TTS failed ({error}); skipped", file=sys.stderr)
            continue
        write_wav(folder / "agent.wav", tracks["agent"])
        write_wav(folder / "customer.wav", tracks["customer"])
        write_wav(folder / "stereo.wav", np.stack([tracks["agent"], tracks["customer"]]))
        write_wav(folder / "mix.wav", tracks["agent"] + tracks["customer"])
        labels = {
            "id": conversation["id"],
            "scenario": conversation["scenario"],
            "engine": args.engine,
            "audio": "mix.wav",
            "stereo_audio": "stereo.wav",
            "stereo_channels": ["agent", "customer"],
            "segments": segments,
        }
        (folder / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
        written += 1
        print(f"{conversation['id']}: {segments[-1]['end']:.1f} s -> {folder}")
    print(f"{written}/{len(conversations)} conversations synthesized with {args.engine}")


if __name__ == "__main__":
    main()
