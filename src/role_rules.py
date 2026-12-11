"""Rule baseline: s = (2*n_agent + n_particle - 2*n_customer) / n_words."""

from __future__ import annotations

from src.dialogue import SpeakerDocument, words

AGENT_PHRASES = (
    "em tên",
    "tổng đài",
    "quý khách",
    "em có thể hỗ trợ",
    "em xin phép",
    "cho em xin",
    "bên em",
    "em kiểm tra",
    "vui lòng",
    "cảm ơn anh",
    "cảm ơn chị",
    "chúc anh",
    "chúc chị",
)
CUSTOMER_PHRASES = (
    "tôi muốn",
    "tôi cần",
    "tôi bị",
    "tôi đã",
    "của tôi",
    "cho tôi hỏi",
    "giúp tôi",
    "em ơi",
    "tại sao",
    "sao lại",
    "mình muốn",
)
POLITE_PARTICLES = frozenset({"dạ", "ạ", "vâng"})


def count_phrases(tokens: list[str], phrases: tuple[str, ...]) -> int:
    padded = f" {' '.join(tokens)} "
    return sum(padded.count(f" {phrase} ") for phrase in phrases)


def rule_score(document: SpeakerDocument) -> float:
    tokens = words(document.text)
    if not tokens:
        return 0.0
    agent = count_phrases(tokens, AGENT_PHRASES)
    customer = count_phrases(tokens, CUSTOMER_PHRASES)
    particles = sum(token in POLITE_PARTICLES for token in tokens)
    return (2 * agent + particles - 2 * customer) / len(tokens)
