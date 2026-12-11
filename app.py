"""Streamlit demo: streamlit run app.py"""

from __future__ import annotations

import io
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.audio import load_channels, to_mono
from src.device import DEVICE_CHOICES
from src.evaluation import find_label_files, load_labels, score_diarization
from src.pipeline import CALL_CENTER_NOTE, Models, PipelineOptions, analyze_audio
from src.player import SPEAKER_COLORS, player_html
from src.role_model import DEFAULT_MODEL_PATH
from src.segmentation import VAD_METHODS

DEMO_DIR = Path("data/demo_audio")

st.set_page_config(page_title="Vietnamese speaker role recognition", layout="wide")


@st.cache_resource(show_spinner=False)
def get_models(device: str) -> Models:
    return Models(device)


st.title("Vietnamese two-speaker transcript")
st.caption(
    "Offline file processing: voice activity detection → speaker embeddings (WavLM) → two-speaker "
    "clustering → PhoWhisper-tiny transcript. Speaker A is whoever speaks first; A/B are neutral labels."
)

with st.sidebar:
    st.header("Options")
    conversation_type = st.radio(
        "Conversation type",
        ("General (speakers A/B only)", "Call-center (add agent/customer estimate)"),
        help="Roles are only estimated for call-center calls; the classifier knows nothing else.",
    )
    call_center = conversation_type.startswith("Call-center")
    with st.expander("Advanced"):
        vad = st.selectbox("VAD", VAD_METHODS, index=0)
        device = st.selectbox("Device", DEVICE_CHOICES, index=0, help="auto = CUDA only if ≥2 GiB GPU memory is free")
        stereo = st.checkbox("Stereo file: one speaker per channel (skip clustering)")

source = st.radio("Input", ("Generated sample", "Upload a recording"), horizontal=True)
labels = None
audio_source = None
if source == "Generated sample":
    samples = find_label_files([str(DEMO_DIR)]) if DEMO_DIR.exists() else []
    if not samples:
        st.info("No generated samples yet. Create some with: `python -m scripts.make_demo_audio --n 4`")
    else:
        chosen = st.selectbox("Sample", samples, format_func=lambda p: p.parent.name)
        labels = load_labels(chosen)
        audio_source = labels["stereo_audio_path"] if stereo and labels.get("stereo_audio") else labels["audio_path"]
        st.caption(f"Synthetic TTS conversation ({labels.get('engine', 'tts')}), scenario: {labels.get('scenario')}")
else:
    upload = st.file_uploader("Two-person recording", type=["wav", "flac", "ogg", "mp3"])
    if upload is not None:
        audio_source = io.BytesIO(upload.getvalue())
        st.caption("Processed locally on this machine; the recording is not sent anywhere.")

if call_center:
    st.info(CALL_CENTER_NOTE, icon="⚠️")  # blue callout: the palette avoids yellow text
    if not DEFAULT_MODEL_PATH.exists():
        st.error(f"{DEFAULT_MODEL_PATH} is missing. Train it first: `python -m src.train_role_model`")

run = st.button("Analyze", type="primary", disabled=audio_source is None)
if run:
    try:
        channels = load_channels(audio_source)
    except Exception as error:
        st.error(f"Could not read the audio file: {error}")
        st.stop()
    progress = st.progress(0.0, text="Loading models…")
    options = PipelineOptions(vad=vad, stereo_speakers=stereo, call_center=call_center and DEFAULT_MODEL_PATH.exists())
    try:
        result = analyze_audio(
            channels, get_models(device), options, lambda f, message: progress.progress(min(f, 1.0), text=message)
        )
    except ValueError as error:
        st.error(str(error))
        st.stop()
    progress.empty()
    st.session_state["analysis"] = {"result": result, "samples": to_mono(channels), "labels": labels}

analysis = st.session_state.get("analysis")
if analysis:
    result, labels = analysis["result"], analysis["labels"]
    diarization = result["diarization"]
    for warning in diarization["warnings"]:
        st.info(warning, icon="⚠️")
    columns = st.columns(4)
    columns[0].metric("Duration", f"{result['audio']['duration_seconds']:.1f} s")
    columns[1].metric("Speech segments", len(result["segments"]))
    columns[2].metric("Speakers found", diarization["num_speakers"])
    columns[3].metric("Total time", f"{sum(result['timings_seconds'].values()):.1f} s ({result['device']})")

    if labels:
        score = score_diarization(result["segments"], labels["segments"])
        if score["segments"]:
            mapping = ", ".join(f"{k} → {v}" for k, v in score["mapping"].items())
            st.success(
                f"Ground truth: {score['correct']}/{score['segments']} segments assigned to the right speaker "
                f"({score['accuracy']:.1%}; mapping {mapping})."
            )

    components.html(player_html(analysis["samples"], result["segments"]), height=540)

    st.subheader("Call-center role estimate")
    roles = result.get("roles")
    if roles is None:
        st.caption("Not computed. Choose the call-center conversation type to estimate agent/customer.")
    elif roles["status"] != "ok":
        st.info(f"Roles unavailable: {roles['reason']}")
    else:
        st.caption(
            "Separate from the neutral A/B transcript. Agent score = classifier probability of sounding "
            "like a call-center agent; the higher score is called agent."
        )
        st.table(
            [
                {"speaker": speaker, "agent score": f"{score:.4f}", "estimated role": roles["roles"][speaker]}
                for speaker, score in roles["scores"].items()
            ]
        )
        st.write(f"Score margin: **{roles['margin']:.4f}** (small margins are unreliable).")
        if labels and score["segments"] and set(score["mapping"].values()) == {"agent", "customer"}:
            truth = score["mapping"]
            agreed = all(truth.get(s) == r for s, r in roles["roles"].items())
            st.write(f"Compared with the sample's ground truth: {'correct' if agreed else 'wrong'}.")

    st.download_button(
        "Download JSON",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="transcript.json",
        mime="application/json",
    )
    st.caption(
        " ".join(f":{'blue' if s == 'A' else 'green'}[Speaker {s}]" for s in SPEAKER_COLORS)
        + " · timings per stage: "
        + ", ".join(f"{k} {v:.1f}s" for k, v in result["timings_seconds"].items())
    )
