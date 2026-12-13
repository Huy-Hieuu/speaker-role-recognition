# Speaker Role Recognition

Vietnamese two-speaker audio diarization and call-center role recognition.

This project recreates the approach described in *Speaker Role Recognition for Live Vietnamese Conversations* (Nhom3_report.pdf). The original source code, datasets, checkpoints and experiment results are not available; everything here is a from-scratch reimplementation, and the report's numbers are **not** reproduced by this repository. Run the evaluation commands below to get numbers for your own run.

The target is offline audio-file processing (not streaming): voice activity detection, Vietnamese speech recognition, speaker clustering and transcript-based role classification. Agent/customer roles apply to call-center conversations only, never to arbitrary interviews or podcasts.

```mermaid
flowchart LR
  audio[Recording<br/>mono or stereo] --> norm[mono 16 kHz]
  norm --> vad[VAD<br/>Silero or energy]
  vad --> emb[WavLM x-vector<br/>per segment]
  emb --> clu[Ward clustering on segments ≥1.5 s<br/>short ones → nearest centroid]
  vad --> asr[PhoWhisper-tiny]
  clu --> out[Transcript: speaker A/B + text]
  asr --> out
  out -. call-center mode only .-> role[PhoBERT + LR<br/>agent / customer + scores]
```

| Stage | Implementation | File |
|---|---|---|
| Audio input | any rate/channels → float32 16 kHz (`soundfile` + polyphase resampling) | `src/audio.py` |
| VAD | Silero (min silence 250 ms, padding 60 ms) or energy (25 ms window, 10 ms hop, 30 dB below peak, gaps < 300 ms joined) | `src/segmentation.py` |
| ASR | `vinai/PhoWhisper-tiny` via `transformers` | `src/asr.py` |
| Speakers | `microsoft/wavlm-base-plus-sv` L2-normalized x-vectors; segments < 0.6 s are tiled to 0.6 s; Ward clustering into two speakers on segments ≥ 1.5 s, shorter segments go to the most cosine-similar centroid; A = first speaker | `src/diarize.py` |
| Stereo path | 2-channel file with one speaker per channel: per-channel VAD + ASR, no embeddings/clustering | `src/pipeline.py` |
| Role rules | `s = (2·n_agent + n_particle − 2·n_customer) / n_words` | `src/role_rules.py` |
| Role model | underthesea word segmentation → frozen `vinai/phobert-base-v2` mean pooling + 4 handcrafted features → StandardScaler → logistic regression | `src/role_model.py` |
| Pipeline/CLI | one owner used by the CLI, evaluation scripts and the app | `src/pipeline.py` |
| App | Streamlit + a self-contained HTML player | `app.py`, `src/player.py` |

## Setup

Requirements: Linux or macOS, Python 3.10–3.12, about 6 GB of disk for the environment (PyTorch with CUDA libraries) and about 1.3 GB for the model weights. A GPU is optional; everything runs on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.6.0`, whose PyPI wheels are built for CUDA 12.4 (NVIDIA driver ≥ 550) and also run on machines without a GPU.

Model downloads happen on first use from the Hugging Face Hub:

| Model | Used for | Size |
|---|---|---|
| `vinai/PhoWhisper-tiny` | speech recognition | ~150 MB |
| `microsoft/wavlm-base-plus-sv` | speaker embeddings | ~400 MB |
| `vinai/phobert-base-v2` | role classifier text embeddings (report's choice, default) | ~540 MB |
| `vinai/phobert-base` | same architecture, PhoBERT v1; ungated alternative | ~540 MB |
| `facebook/mms-tts-vie` | demo audio generation only | ~145 MB |
| Silero VAD | voice activity detection | bundled in the `silero-vad` package |

`vinai/phobert-base-v2` is a **gated** repository: accept its terms on <https://huggingface.co/vinai/phobert-base-v2> and log in (`hf auth login`) before training with it. Without a Hugging Face account, train with `--text-model vinai/phobert-base` (no token needed). The chosen checkpoint is saved inside `models/role_model.joblib`, and the CLI, app and evaluation scripts load that same checkpoint, so training and inference features always match. The other models need no token.

Cache locations: Hugging Face weights go to `$HF_HOME/hub` (default `~/.cache/huggingface/hub`); set `HF_HOME` to move them. The underthesea word segmenter ships inside its package. Generated files stay inside the repository and are ignored by Git: `data/synthetic/`, `data/demo_audio/`, `models/`, `outputs/`.

### CPU or GPU

Every command takes `--device auto|cpu|cuda` (the app has the same choice under *Advanced*). `auto` uses CUDA only when a GPU with at least 2 GiB of free memory is visible, otherwise the CPU. `cuda` fails loudly if CUDA is unavailable. The three models together need well under 2 GiB of GPU memory.

## Walkthrough

All commands run from the repository root with the virtual environment active.

### 1. Generate the synthetic training data

```bash
python -m scripts.generate_synthetic_data
```

Expected output:

```text
train: 140 conversations -> data/synthetic/train.jsonl
val: 30 conversations -> data/synthetic/val.jsonl
test: 30 conversations -> data/synthetic/test.jsonl
```

200 call-center conversations (40 each of billing, cancellation, complaint, order_status, tech_support), generated from templates with a fixed seed (`--seed 13`), so the files are identical on every run. Splits are 70/15/15 per scenario and no conversation text appears twice across splits. About 25% of conversations start with the customer, so "speaks first" is not a perfect agent cue.

`data/eval_handwritten.jsonl` holds 16 conversations written by hand for this repository, in different phrasing and businesses (banks, restaurants, ride-hailing, utilities…), independent of the generator templates.

**Generalization limit:** the synthetic conversations share templates across train/val/test, so near-perfect scores on the synthetic test split mostly measure template memorization. The handwritten set is a slightly harder check, but neither is real call-center speech. Expect lower accuracy on real calls, and treat the role output as an estimate.

### 2. Train the role classifier

```bash
python -m src.train_role_model --device auto                                   # PhoBERT-base-v2 (gated, needs hf auth login)
python -m src.train_role_model --device auto --text-model vinai/phobert-base   # no Hugging Face account needed
```

Expected output (the numbers come from your run):

```text
device=cpu train_conversations=140 rows=280 features=all text_model=vinai/phobert-base-v2
val agent-pick accuracy: 30/30 (100.0%), mean margin 0.9xx
saved models/role_model.joblib in NN.N s
```

Each training conversation becomes two rows: all agent turns joined into one document and all customer turns into another, built by the same `speaker_documents` function that turns pipeline segments into per-speaker documents at inference time. Features per document:

- PhoBERT embedding: text is word-segmented with underthesea and run through frozen PhoBERT-base-v2. PhoBERT accepts 256 positions, so long documents are **chunked** (254 tokens + `<s>`/`</s>` per chunk, nothing truncated) and the embedding is the token-weighted mean of all chunks' last hidden states.
- `particle_density`: share of words that are "dạ", "ạ" or "vâng".
- `question_density`: question marks per turn (ASR output often lacks them).
- `avg_turn_words`: words per turn.
- `spoke_first`: 1 if this speaker said the first words.

`--features embedding|handcrafted` trains the reduced variants used in the ablation.

### 3. Generate demo audio

```bash
python -m scripts.make_demo_audio --n 4
```

This synthesizes the first 4 handwritten conversations with two voices into `data/demo_audio/<id>/` (`mix.wav`, `stereo.wav`, `agent.wav`, `customer.wav`, `labels.json`). It prints one line per conversation, for example `hw-01: 41.3 s -> data/demo_audio/hw-01`, then `4/4 conversations synthesized with mms`.

- Default engine `mms`: `facebook/mms-tts-vie` runs locally. It has one voice, so the customer is the same voice pitch-shifted down 4 semitones and spoken 10% faster. The weights are licensed CC-BY-NC-4.0 (non-commercial use).
- Opt-in engine `edge`: `pip install edge-tts`, then `python -m scripts.make_demo_audio --n 4 --engine edge`. Uses Microsoft's online voices `vi-VN-HoaiMyNeural` and `vi-VN-NamMinhNeural`; the conversation **text** is sent to Microsoft. No recordings are ever uploaded by this project.

All demo audio is synthetic speech from newly written text; no company or customer recordings are used.

### 4. Analyze a recording from the command line

```bash
python -m src.pipeline data/demo_audio/hw-01/mix.wav --out outputs/hw-01.json
python -m src.pipeline data/demo_audio/hw-01/mix.wav --call-center --out outputs/hw-01-roles.json
python -m src.pipeline data/demo_audio/hw-01/stereo.wav --stereo-speakers --call-center
python -m src.pipeline my_recording.mp3 --vad energy --device cpu
```

Progress goes to stderr (`[ 35%] Segment 1/12: speech recognition`). The JSON result:

```json
{
  "audio": {"path": "...", "duration_seconds": 41.3, "sample_rate": 16000, "channels": 1, "mode": "mono_mix"},
  "device": "cpu",
  "vad": "silero",
  "diarization": {"method": "ward_long_segments", "num_speakers": 2, "centroid_similarity": 0.41, "warnings": []},
  "speakers": {"A": {"segments": 6, "speech_seconds": 20.1}, "B": {"segments": 6, "speech_seconds": 15.7}},
  "segments": [{"index": 0, "start": 0.27, "end": 4.9, "speaker": "A", "text": "..."}],
  "roles": {"mode": "call_center", "status": "ok", "scores": {"A": 0.98, "B": 0.03},
            "roles": {"A": "agent", "B": "customer"}, "margin": 0.95, "note": "..."},
  "timings_seconds": {"vad": 0.2, "speaker_embedding_and_clustering": 3.1, "asr": 9.8, "roles": 2.0}
}
```

`roles` is `null` unless `--call-center` is given. Supported inputs: WAV, FLAC, OGG and MP3 at any sample rate; multi-channel audio is averaged to mono unless `--stereo-speakers` is set.

Honest edge cases instead of invented speakers:

| Input | Result |
|---|---|
| silence / no speech | no segments, `num_speakers: 0`, roles `unavailable` |
| a single speech segment | one speaker `A`, warning |
| fewer than two segments ≥ 1.5 s | all segments clustered, warning that separation is less reliable |
| both clusters sound like one voice (centroid cosine ≥ 0.86) | one speaker `A`, warning |
| call-center mode with ≠ 2 speakers | roles `unavailable` with the reason |

### 5. Run the Streamlit app

```bash
streamlit run app.py --server.port 8501
```

Open <http://localhost:8501>. Pick **Generated sample** (from step 3) or **Upload a recording**, then press **Analyze**. You should see a progress bar with the current stage (speaker embedding, clustering, speech recognition per segment), then:

- an audio player and a waveform colored by speaker (blue = Speaker A, green = Speaker B, grey = no speech) with a red playhead;
- the transcript rows; the row being played is highlighted (dark background, white text, red edge) and scrolled into view; clicking a row or the waveform seeks there;
- for generated samples, how many segments were assigned to the right speaker;
- a separate *Call-center role estimate* section only when the sidebar's conversation type is *Call-center*, showing each speaker's agent score, the margin and a warning that roles mean nothing for podcasts or interviews;
- a JSON download identical to the CLI output.

### 6. Evaluate

```bash
python -m scripts.evaluate                    # rules vs PhoBERT + LR on clean text (test + eval_handwritten)
python -m scripts.evaluate_asr_robustness     # same, clean text vs PhoWhisper transcripts of data/demo_audio
python -m scripts.ablation_features           # embedding / handcrafted / both, clean vs ASR text
python -m scripts.evaluate_mono               # speaker separation on mono mixes, Silero vs energy VAD
```

Each script prints a Markdown table with counts (`correct/total`), accuracy and score margins, and writes JSON under `outputs/`. "Margin" is |score(speaker 1) − score(speaker 2)|: rule-score units for the rules, probability for PhoBERT + LR. The ASR scripts share one cached transcription run (`outputs/asr_transcripts.json`; delete it to re-transcribe). Generate more demo audio (`--n 16`) for larger evaluation sets; on CPU, expect roughly a minute per conversation for synthesis and transcription.

#### Per-component evaluation

Each model also has its own evaluation, with ground-truth input instead of the upstream model's output, plus an end-to-end run that attributes errors to each model:

```bash
python -m scripts.evaluate_vad          # VAD: frame F1, miss / false-alarm rate, boundary error
python -m scripts.evaluate_speaker      # WavLM: EER and minDCF on VIVOS test speaker pairs
python -m scripts.evaluate_clustering   # Ward clustering on reference segments: DER confusion, purity, coverage
python -m scripts.evaluate_asr          # PhoWhisper: WER/CER on reference segments vs VAD segments
python -m scripts.evaluate --out outputs/eval/role/results.json   # role classifier on clean text
python -m scripts.evaluate_e2e          # full system, then one model at a time replaced by ground truth
```

Each writes `outputs/eval/<component>/results.json`. The walkthrough with observed numbers and how to read them is in [docs/component-evaluation.md](docs/component-evaluation.md).

### Evaluating your own labeled recordings

`scripts.evaluate_mono` (and `scripts.evaluate_asr_robustness` when you have separated channels) accepts any folder containing `labels.json` files or the JSON files themselves:

```json
{
  "audio": "interview.wav",
  "segments": [
    {"start": 0.0, "end": 4.2, "speaker": "host"},
    {"start": 4.6, "end": 12.9, "speaker": "guest"}
  ],
  "stereo_audio": "interview_stereo.wav",
  "stereo_channels": ["host", "guest"]
}
```

Paths are relative to the JSON file; `stereo_audio`/`stereo_channels` and per-segment `text` are optional, speaker names are free-form. Example: `python -m scripts.evaluate_mono recordings/interview/labels.json --vad silero`. Each detected segment is scored against the reference speaker it overlaps most, under the best A/B → speaker mapping; balanced accuracy and the majority-class baseline are reported because real conversations are often dominated by one speaker. Role accuracy (`evaluate_asr_robustness`) is only meaningful when the speaker names are `agent` and `customer`.

## Tests and lint

```bash
python -m pytest     # unit tests; no model downloads needed
ruff check . && ruff format --check .
```

The tests cover silence and empty audio, energy-VAD gap joining and threshold, stereo vs mono loading, the two-speaker clustering edge cases (no/one segment, too few long segments, one voice, A = first speaker), deterministic and disjoint data splits, feature parity between training rows and pipeline output, the call-center role restrictions, oracle inputs replacing VAD, speakers and text, and the per-component metrics (frame F1, boundary error, DER parts, purity/coverage, EER/minDCF, WER/CER) on hand-checkable cases. They use small stand-ins for the neural models; the real models are exercised by the walkthrough commands above.

## Limitations

- Exactly two speakers are assumed; overlapping speech is not handled.
- Role training data is synthetic and call-center only. Roles are not meaningful for interviews, podcasts or other conversation types, which is why the default output uses neutral A/B labels.
- Synthetic TTS voices are much easier to separate than real voices; diarization numbers on demo audio are an upper bound.
- PhoWhisper-tiny is the smallest PhoWhisper; transcripts of noisy or accented speech can be poor, and the handcrafted features (particles, question marks) are sensitive to ASR errors.
- Whole files are processed offline; this is not a streaming system.
