import numpy as np
import pytest

from scripts.generate_synthetic_data import SCENARIOS, generate_dataset
from src.data import load_split, role_documents, training_rows
from src.dialogue import speaker_documents
from src.evaluation import score_diarization
from src.role_model import decide_call_center_roles, fit_role_classifier, handcrafted_features
from src.role_rules import rule_score


def conversation_text(conversation):
    return "\n".join(turn["text"] for turn in conversation["turns"])


def test_splits_are_deterministic_stratified_and_disjoint():
    first, again = generate_dataset(200, seed=13), generate_dataset(200, seed=13)
    assert first == again
    assert {name: len(rows) for name, rows in first.items()} == {"train": 140, "val": 30, "test": 30}
    for rows in first.values():
        assert {row["scenario"] for row in rows} == set(SCENARIOS)
    texts = [conversation_text(c) for rows in first.values() for c in rows]
    assert len(texts) == len(set(texts))
    assert generate_dataset(200, seed=14) != first


def test_handwritten_set_is_independent_of_synthetic_data():
    handwritten = load_split("eval_handwritten")
    assert len(handwritten) == 16
    synthetic = {conversation_text(c) for rows in generate_dataset().values() for c in rows}
    synthetic_turns = {t["text"] for rows in generate_dataset().values() for c in rows for t in c["turns"]}
    assert not synthetic & {conversation_text(c) for c in handwritten}
    assert not synthetic_turns & {t["text"] for c in handwritten for t in c["turns"]}


def test_training_rows_and_pipeline_utterances_give_identical_features():
    conversation = {
        "turns": [
            {"role": "customer", "text": "Alo, tổng đài phải không?"},
            {"role": "agent", "text": "Dạ đúng rồi ạ."},
            {"role": "agent", "text": "Anh cần hỗ trợ gì ạ?"},
            {"role": "customer", "text": "Tôi muốn hủy gói cước."},
        ]
    }
    documents, labels = training_rows([conversation])
    train_by_label = {int(label): doc for doc, label in zip(documents, labels, strict=True)}
    # The pipeline sees the same speech as ASR segments labelled A/B (customer spoke first -> A).
    pipeline_docs = speaker_documents(
        [
            ("A", "Alo, tổng đài phải không?"),
            ("B", "Dạ đúng rồi ạ."),
            ("B", ""),
            ("B", "Anh cần hỗ trợ gì ạ?"),
            ("A", "Tôi muốn hủy gói cước."),
        ]
    )
    assert np.array_equal(handcrafted_features(train_by_label[1]), handcrafted_features(pipeline_docs["B"]))
    assert np.array_equal(handcrafted_features(train_by_label[0]), handcrafted_features(pipeline_docs["A"]))
    assert pipeline_docs["B"].turns == ("Dạ đúng rồi ạ. Anh cần hỗ trợ gì ạ?",)
    assert pipeline_docs["A"].spoke_first and not pipeline_docs["B"].spoke_first


def test_rules_prefer_the_agent_on_synthetic_test_conversations():
    for conversation in generate_dataset()["test"][:10]:
        docs = role_documents(conversation)
        assert rule_score(docs["agent"]) > rule_score(docs["customer"])


def test_roles_need_exactly_two_speakers_and_report_margin():
    assert decide_call_center_roles({"A": 0.9}) is None
    assert decide_call_center_roles({"A": 0.9, "B": 0.2, "C": 0.1}) is None
    decision = decide_call_center_roles({"A": 0.3, "B": 0.8})
    assert decision.roles == {"A": "customer", "B": "agent"}
    assert decision.margin == pytest.approx(0.5)


def test_handcrafted_classifier_learns_from_aggregated_rows():
    documents, labels = training_rows(generate_dataset()["train"])
    rows = np.stack([handcrafted_features(d) for d in documents])
    classifier = fit_role_classifier(rows, labels, "handcrafted")
    scores = classifier.agent_probabilities(documents[:2], encoder=None)
    assert scores.shape == (2,)
    assert ((scores > 0.5) == labels[:2].astype(bool)).all()


def test_diarization_score_uses_best_label_mapping():
    reference = [
        {"start": 0, "end": 2, "speaker": "host"},
        {"start": 2, "end": 4, "speaker": "guest"},
        {"start": 4, "end": 6, "speaker": "guest"},
    ]
    hypothesis = [
        {"start": 0.1, "end": 1.9, "speaker": "B"},
        {"start": 2.1, "end": 3.9, "speaker": "A"},
        {"start": 4.1, "end": 5.9, "speaker": "B"},
        {"start": 7.0, "end": 8.0, "speaker": "A"},
    ]
    score = score_diarization(hypothesis, reference)
    assert score["segments"] == 3 and score["unmatched"] == 1
    assert score["correct"] == 2
    assert score["majority_baseline"] == pytest.approx(2 / 3, abs=1e-3)
