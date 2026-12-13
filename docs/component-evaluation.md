# Per-component evaluation

This walkthrough evaluates each model of the pipeline on its own, then the whole system.

Each component evaluation has:

- a labeled test set for the task of that model;
- ground-truth (oracle) input instead of the output of the upstream model, so upstream errors do not leak in;
- the standard metric for the task;
- one command that writes `outputs/eval/<component>/results.json`.

```mermaid
flowchart LR
  vad[VAD] --> wavlm[WavLM x-vector] --> clu[Ward clustering] --> asr[PhoWhisper] --> role[Role classifier]
  labels[(labels.json<br/>times, speaker, text)] -. oracle times .-> wavlm
  labels -. oracle times .-> asr
  labels -. oracle speakers .-> role
  labels -. oracle text .-> role
```

## Layout

The evaluations are `python -m scripts.evaluate_<component>` modules in `scripts/`, next to the existing evaluation scripts. We did not add an `eval/` folder: the repository already runs every evaluation as a `scripts` module, writes into the ignored `outputs/` folder and shares helpers through `src/evaluation.py`. A second folder would be a second convention.

| Component | Command | Test set | Oracle input | Metric |
|---|---|---|---|---|
| VAD | `scripts.evaluate_vad` | demo audio | (first model) | frame F1, miss rate, false-alarm rate, boundary error |
| WavLM x-vector | `scripts.evaluate_speaker` | VIVOS test | pre-cut utterances | EER, minDCF, cosine distribution |
| Ward clustering | `scripts.evaluate_clustering` | demo audio, VIVOS pairs | reference segment times | DER confusion, purity, coverage |
| PhoWhisper ASR | `scripts.evaluate_asr` | demo audio, VIVOS test | reference segment times | WER, CER |
| Role classifier | `scripts.evaluate` (existing) | synthetic test, handwritten | reference text | agent-pick accuracy |
| End to end | `scripts.evaluate_e2e` | demo audio | one more model per row | role accuracy, DER parts, WER |

Shared code:

- `src/evaluation.py`: the one label format (`labels.json`: `start`, `end`, `speaker`, `text`), and `reference_oracle(labels, components)`, which turns the labels into oracle input.
- `src/pipeline.py`: `analyze_audio(..., oracle=Oracle(...))`. An `Oracle` field replaces the output of one model: `segments` replace VAD, `speakers` replace WavLM + clustering, `texts` replace ASR. Without an oracle the pipeline does not change.
- `src/metrics.py`: all metrics (frame scores, boundary error, DER parts, purity/coverage, EER/minDCF, WER/CER). The unit tests are in `tests/test_metrics.py`.
- `src/vivos.py`: the VIVOS loader and the embedding cache.

## Before you start

1. Activate the environment and go to the repository root.
2. Make the labeled demo audio. All 16 handwritten conversations give a larger test set:

   ```bash
   python -m scripts.generate_synthetic_data
   python -m src.train_role_model --device auto          # or add --text-model vinai/phobert-base
   python -m scripts.make_demo_audio --n 16
   ```

3. Check that `data/demo_audio/hw-01/labels.json` exists.

Every command takes `--device auto|cpu|cuda` (the VAD evaluation needs no device). Everything runs on CPU.

### About the data

- **Demo audio** is synthetic speech (MMS TTS, one voice, customer pitch-shifted). Its labels come from the TTS clip edges. The two voices are easy to separate, so speaker numbers on demo audio are an upper bound.
- **VIVOS** (AILAB, VNU-HCM) is real Vietnamese read speech with speaker ids. Its license is **CC BY-NC-SA 4.0**: non-commercial (learning and research) use only, with attribution, and derived work under the same license. The first run downloads only the test split (one parquet file, about 85 MB, 760 utterances, 19 speakers) into the Hugging Face cache (`$HF_HOME/hub`). The repository contains only the loader code, never VIVOS audio.
- **Your own recordings**: every command that takes paths accepts any folder with `labels.json` files (format in `src/evaluation.py`). The role metrics need the speaker names `agent` and `customer`.

## 1. VAD (Silero, energy)

**What it measures.** VAD alone. The input is the mono mix. The reference is the union of the labeled segments.

1. Run:

   ```bash
   python -m scripts.evaluate_vad                       # both VADs on data/demo_audio
   python -m scripts.evaluate_vad my_labels/ --vad silero
   ```

2. Output format:

   ```text
   16 labeled file(s), 10 ms frames
   | VAD | frame F1 | precision | recall | miss rate | false-alarm rate | boundary error mean / median / p90 | regions ref / detected |
   | silero | ... |
   | energy | ... |
   wrote outputs/eval/vad/results.json
   ```

3. How to read it:

   | Column | Meaning | Good | Bad |
   |---|---|---|---|
   | frame F1 | harmonic mean of precision and recall on 10 ms frames | near 1.0 | below about 0.9 |
   | miss rate | missed speech ÷ reference speech | near 0 % | high: speech is cut, so words are lost for ASR |
   | false-alarm rate | detected speech ÷ reference **non-speech** | near 0 % | high: noise and silence go to ASR and clustering |
   | boundary error | distance from each reference region start (end) to the nearest detected start (end) | tens of ms | hundreds of ms |
   | regions ref / detected | speech regions after merging touching segments | about equal | detected ≫ ref: turns split at pauses; detected ≪ ref: turns joined |

4. How to tell it worked: one row per VAD, and `results.json` has `per_file` scores for each labels file.

Note: there is no forgiveness collar. When the VAD joins two turns, the reference boundaries inside the joint get a large error. This is intended: joined turns are a real problem for clustering.

Caveat (inference from the demo labels): the demo labels span the whole TTS clip, and MMS clips start and end with short silence. On demo audio, part of the "miss" and of the boundary error is this silence, not a VAD error. Real hand-labeled audio does not have this effect.

## 2. WavLM x-vector (microsoft/wavlm-base-plus-sv)

**What it measures.** The speaker embedding alone, as speaker verification. The input is pre-cut VIVOS utterances. Every pair of utterances is one trial: target (same speaker) or non-target (different speakers). The score is the cosine of the two L2-normalized x-vectors.

1. Run (the first run downloads the VIVOS test split and caches the embeddings in `outputs/eval/speaker/vivos_embeddings.npz`):

   ```bash
   python -m scripts.evaluate_speaker
   ```

   Behind a proxy, set `HTTPS_PROXY` for the download.

2. Output format:

   ```text
   760 VIVOS test utterances, 19 speakers, 14820 same-speaker + 273600 different-speaker trials, device=cpu
   | EER | EER threshold | minDCF (p_target=0.01) | cos 0.86: miss / FA |
   | cosine | mean | std | p5 | p50 | p95 |
   | same_speaker | ... |
   | different_speaker | ... |
   wrote outputs/eval/speaker/results.json
   ```

3. How to read it:

   | Value | Meaning | Good | Bad |
   |---|---|---|---|
   | EER | the error rate where miss rate = false-alarm rate | a few % | 15 % or more |
   | EER threshold | cosine at the EER point | close to the pipeline threshold 0.86 | far from 0.86: the threshold does not fit this data |
   | minDCF | lowest detection cost (C_miss = C_fa = 1, p_target 0.01), normalized | well below 1 | near 1: no better than always saying "different" |
   | cos 0.86: miss / FA | rates at `SAME_SPEAKER_SIMILARITY`, the value the pipeline uses | both low | high FA: different voices look like one voice |
   | cosine table | distribution of same and different pairs | small overlap: different-speaker p95 below same-speaker p5 | large overlap |

   `results.json` also has a histogram (`histogram_edges`, `histogram_counts`) for each distribution.

4. How to tell it worked: the trial counts are as above, and the same-speaker mean is higher than the different-speaker mean.

Note: the pipeline compares the **centroids** of two clusters with 0.86, not single utterances. Centroids are less noisy, so the rates at 0.86 are only an estimate for the pipeline decision.

## 3. Ward clustering

**What it measures.** Clustering alone, with oracle segment times (no VAD). Two test sets:

- **labeled_audio**: the pipeline runs on each demo file with the reference segments. WavLM embeds each segment, then `cluster_two_speakers` runs.
- **vivos**: 50 two-speaker conversations from real VIVOS speakers (seed 13): two random speakers, 5 utterances each, alternating, 0.5 s apart. The cached x-vectors from step 2 are the embeddings.

1. Run:

   ```bash
   python -m scripts.evaluate_clustering                          # demo audio + 50 VIVOS conversations
   python -m scripts.evaluate_clustering --vivos-conversations 0  # demo audio only, no download
   ```

2. Output format:

   ```text
   | test set | conversations | confusion (DER) | mean purity | mean coverage | segment accuracy | one speaker |
   | labeled_audio | 16 | ... |
   | vivos | 50 | ... |
   wrote outputs/eval/cluster/results.json
   ```

3. How to read it:

   | Column | Meaning | Good | Bad |
   |---|---|---|---|
   | confusion (DER) | speech given to the wrong speaker ÷ reference speech; miss and false alarm are zero here because the segments are the reference | near 0 % | about 50 % for a file means the whole second speaker is lost |
   | mean purity | how much each cluster holds one speaker only | near 1.0 | low: clusters mix voices |
   | mean coverage | how much each speaker stays in one cluster | near 1.0 | low: one voice is split |
   | segment accuracy | share of segments with the right speaker (the `evaluate_mono` measure) | near 100 % | |
   | one speaker | files where clustering reported one speaker (centroid cosine ≥ 0.86) | 0 | high: the same-voice check merges two real speakers |

4. How to tell it worked: both rows appear, and `per_conversation` lists the speaker pair of each VIVOS conversation.

`scripts/evaluate_mono.py` still measures VAD → WavLM → clustering together. This evaluation removes VAD from that chain.

## 4. ASR (PhoWhisper-tiny)

**What it measures.** ASR alone on reference segments, compared with ASR on VAD segments. Text is lowercased and punctuation is removed before scoring.

1. Run:

   ```bash
   python -m scripts.evaluate_asr                          # demo audio + 200 VIVOS utterances
   python -m scripts.evaluate_asr --vivos-utterances 0     # demo audio only
   ```

2. Output format:

   ```text
   16 labeled file(s), vinai/PhoWhisper-tiny, device=cpu
   | input | reference words | WER | CER |
   | oracle_segments_per_segment | ... |
   | oracle_segments_per_conversation | ... |
   | silero_vad_segments_per_conversation | ... |
   | vivos_utterances | ... |
   wrote outputs/eval/asr/results.json
   ```

3. How to read it:

   | Row | Meaning |
   |---|---|
   | oracle_segments_per_segment | WER of PhoWhisper on each reference segment, pooled over all segments. This is the ASR error itself. |
   | oracle_segments_per_conversation | the same transcripts, scored as one text per conversation |
   | silero_vad_segments_per_conversation | the normal pipeline (VAD segments), one text per conversation. VAD segments do not align with the reference, so only this level compares fairly with the row above. |
   | vivos_utterances | WER on real read speech (synthetic TTS speech can be easier or harder than real speech) |

   WER and CER: lower is better; 0 % is perfect. If the VAD row is much higher than the oracle row, VAD cuts words; if they are about equal, the ASR error comes from PhoWhisper itself. `per_file` in `results.json` has three reference/hypothesis examples per file.

4. How to tell it worked: `reference words` is the same in the three demo rows.

## 5. Role classifier

**What it measures.** The role classifier on clean (reference) text. This is the existing `scripts/evaluate.py`; this suite reuses it without changes.

1. Run:

   ```bash
   python -m scripts.evaluate --out outputs/eval/role/results.json
   ```

2. Output format: one row per method (`rules`, `phobert_lr`), one column per test set (`test`, `eval_handwritten`), each cell `correct/total (accuracy), mean margin, min margin`.
3. How to read it: accuracy near 100 % with a large minimum margin is good. A small margin means a decision that is near a tie. The synthetic test set shares templates with training, so it is easier than real calls (see the README).

## 6. End to end and error attribution

**What it measures.** The full system in call-center mode. Then each row replaces one more model with ground truth. The change from one row to the next is the error that the replaced model causes.

1. Run:

   ```bash
   python -m scripts.evaluate_e2e                # Silero VAD
   python -m scripts.evaluate_e2e --vad energy
   ```

2. Output format:

   ```text
   16 labeled conversation(s), VAD=silero, device=cpu
   | row | role accuracy | DER | miss | false alarm | confusion | WER | role accuracy gain | DER drop | WER drop |
   | system | c/n (..%) | ... | - | - | - |
   | oracle VAD | ... |
   | + oracle speakers | ... |
   | + oracle ASR | ... |
   wrote outputs/eval/e2e/results.json
   ```

3. The rows:

   | Row | Replaced by ground truth | Models still running |
   |---|---|---|
   | system | nothing | VAD, WavLM + clustering, ASR, role classifier |
   | oracle VAD | segment times | WavLM + clustering, ASR, role classifier |
   | + oracle speakers | segment times, speakers | ASR, role classifier |
   | + oracle ASR | segment times, speakers, text | role classifier |

4. How to read the table:

   1. **role accuracy**: a conversation is correct when the speaker that gets the agent role is the reference agent. If the pipeline cannot give roles (for example it found one speaker), the conversation counts as wrong.
   2. **DER = miss + false alarm + confusion**, as fractions of reference speech, without a collar. Miss and false alarm come from VAD. Confusion comes from WavLM + clustering. So the DER parts already split the diarization error by model in the `system` row.
   3. **gain / drop columns**: the difference to the row above.
      - The gain on `oracle VAD` is the error that VAD causes (including its effect on clustering and ASR downstream).
      - The gain on `+ oracle speakers` is the error that WavLM + clustering causes.
      - The gain on `+ oracle ASR` is the error that PhoWhisper causes.
      - The `+ oracle ASR` row is the role classifier alone. It is the same measure as step 5 on the conversations of the demo audio.
   4. A large gain shows which model to improve first. A gain near zero means the model is not the bottleneck on this data.
   5. The order of the rows matters. A model that only fails on inputs from a bad upstream model shows its error in the upstream row.

5. How to tell it worked: four rows, the `+ oracle ASR` row has WER 0 % and DER 0 %, and the `oracle VAD` row has miss and false alarm 0 %.

`scripts/evaluate_asr_robustness.py` is a related check: it runs the stereo path (true speaker per channel, VAD + ASR) and compares role accuracy on clean vs ASR text. It shares `agent_pick_accuracy` and the role scorers with this suite.

## Tests

```bash
python -m pytest tests/test_metrics.py tests/test_pipeline_output.py
```

The metric tests use small cases that you can check by hand: frame F1 for half-overlapping speech, boundary error for joined turns, DER with a known miss, false alarm and confusion, purity vs coverage when a speaker is split, EER and minDCF on six scores, WER and CER with one substitution and one deletion. The pipeline tests check that oracle input replaces VAD, speakers and text.
