"""Per-speaker documents built the same way for training data and pipeline output."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

WORD_PATTERN = re.compile(r"\w+", re.UNICODE)


def words(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class SpeakerDocument:
    speaker: str
    turns: tuple[str, ...]
    spoke_first: bool

    @property
    def text(self) -> str:
        return " ".join(self.turns)


def speaker_documents(utterances: Iterable[tuple[str, str]]) -> dict[str, SpeakerDocument]:
    """Group time-ordered (speaker, text) utterances into one document per speaker.

    Consecutive utterances by the same speaker form one turn; utterances with no
    words are ignored, so `spoke_first` marks the first speaker who said something.
    """
    turns: list[tuple[str, list[str]]] = []
    for speaker, text in utterances:
        text = text.strip()
        if not words(text):
            continue
        if turns and turns[-1][0] == speaker:
            turns[-1][1].append(text)
        else:
            turns.append((speaker, [text]))
    by_speaker: dict[str, list[str]] = {}
    for speaker, parts in turns:
        by_speaker.setdefault(speaker, []).append(" ".join(parts))
    first = turns[0][0] if turns else None
    return {
        speaker: SpeakerDocument(speaker, tuple(speaker_turns), speaker == first)
        for speaker, speaker_turns in by_speaker.items()
    }
