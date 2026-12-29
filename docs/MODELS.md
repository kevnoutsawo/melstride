# Model candidates

Models `melstride` could offer, per task and hardware tier. This is a planning
list: what ships today is in `crates/melstride-models/manifest.toml` and the README.

Strategy: offering a range of models per tier is one of Melstride's strengths. For
each capability, aim for the best permissively licensed model at every tier
(T0–T4), so every machine gets the right balance of quality, speed and memory.

Researched 2026-12-15: a draft from Gemini 4 Neon (web research), then the
decisive claims checked against the primary pages (model cards, LICENSE files,
runtime READMEs). The **Check** column says which:

- **Verified**: licence and runtime support read on the primary page today.
- **Partly**: runtime support verified (it is in the transcribe.cpp or
  sherpa-onnx model list); the licence or numbers come from the draft.
- **Draft**: from the research draft only. Check before adding.

Speed and latency figures are vendor numbers unless marked measured. Nothing
enters the registry until we measure it with `melstride bench`.

## The three models asked about

| Model | What it is | Licence | Runs without Python? | Verdict |
|---|---|---|---|---|
| [Cactus Whistle](https://cactuscompute.com/blog/whistle) (2026-10-02) | Speech-to-text, 7 European languages, one 16.9 MB file, word timestamps | Apache-2.0 (HF tags for the model and the engine; LICENSE files not read) | Yes, but only in Cactus's own C++ engine (`.cact` format, C API). No GGUF or ONNX | **Later**: needs its own small runner (FFI or subprocess). Superb T0 candidate once wrapped. Streaming isn't described; first token in 11 ms on an M4 Pro |
| [Zyphra ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) (2026-11-09) | Text-to-speech with voice cloning, 43 languages, 44.1 kHz, 800M total / ~100M active (MoE) | Weights Apache-2.0, code MIT. espeak-ng (GPL) is opt-in only | Yes: official C++/ggml server and CLI on CPU, CUDA, Metal, Vulkan. GGUF backbone 663 MB + codec 452 MB | **Add** for TTS at T2 (T1 if our CPU bench allows; vendor says <150 ms first audio on an M3 Air). No embedded watermark, so cloning only in the Voice pack with AudioSeal |
| [Fish Audio Realtime1-mini](https://fish.audio/realtime1-mini/) (2026-12-14) | Voice-agent stack: 35B-total / 3B-active "thinker" (speech in, text or tool calls out) + 4.86B turn detector; speech out needs a separate TTS | Fish Audio Community License v1.1: commercial use only under US$500k revenue; hosted services need a separate licence | No: custom PyTorch, vLLM or SGLang, CUDA GPUs | **Exclude**: licence and size. Reachable only through the cloud runner |

## Speech-to-text

| Model | Licence | Runner | Lowest tier | Good for | Verdict | Check |
|---|---|---|---|---|---|---|
| Moonshine streaming tiny / small / medium (34M / 123M / 245M) | MIT | transcribe.cpp, sherpa-onnx | T0 / T1 / T2 | Low-latency English dictation (80 ms lookahead) | Add | Verified (English only) |
| Nemotron 3.5 ASR streaming 0.6B | OpenMDW-1.1 (permissive, no caps) | transcribe.cpp | T1 | Streaming, 35–40 locales, punctuation | Add | Verified; CPU speed is draft |
| Parakeet TDT 0.6B v3 | CC-BY-4.0 | transcribe.cpp, sherpa-onnx | T1 | Fast batch, 25 European languages | Add (Phase 5 default) | Verified |
| Parakeet TDT 0.6B v2 | CC-BY-4.0 | transcribe.cpp | T1 | Fast batch, English | Add | Partly |
| Cohere Transcribe 2.0 Nano (450M) / 2.0 (2B) | Apache-2.0, not gated | transcribe.cpp | T1 / T2 | Most accurate batch model, 14 languages | Add | Verified |
| Qwen3-ASR 0.6B / 1.7B | Apache-2.0 | transcribe.cpp | T1 / T2 | 52 languages and dialects, strong on CJK | Add | Partly |
| Granite Speech 5.0 470M TurboCTC | Apache-2.0 (**not** the `-nc` sibling, which is CC-BY-NC-SA) | transcribe.cpp | T1 | Fast batch | Add | Partly |
| Canary 180M-Flash / 1B-v2 | CC-BY-4.0 | transcribe.cpp | T1 | Speech translation, European languages | Add | Partly |
| Voxtral Mini 4B Realtime | Apache-2.0 | transcribe.cpp | T2 | Multilingual streaming on a GPU | Add | Partly |
| GigaAM v4 | MIT | transcribe.cpp | T1 | Russian | Add | Partly |
| MOSS-Transcribe-Diarize (0.9B) | Apache-2.0 | transcribe.cpp | T2 | Transcript and speakers in one pass | Add | Partly |
| Zipformer streaming (k2-fsa, 14–66M) | Apache-2.0 | sherpa-onnx | T0 | Streaming on low-RAM and ARM machines | Add | Draft |
| Whisper tiny → large-v3, turbo | MIT | whisper.cpp today, transcribe.cpp next | T0–T3 | 99-language fallback | In registry | Verified |
| Cactus Whistle | Apache-2.0 | own engine | T0 | Tiny 7-language dictation | Later | Partly |
| Parakeet Unified EN 0.6B (what Hex ships) | NVIDIA Open Model License (use policy, you indemnify NVIDIA) | transcribe.cpp | T1 | English, writes while you talk | Later, after reading the licence | Partly |
| Nemotron 3.5 Transcribe 30B-A4B | OpenMDW-1.1 | NeMo-Speech.cpp | T4 | 1-hour context with diarization | Later | Draft |

Excluded: Canary-1B 2024 (non-commercial), non-English Moonshine (community
licence, ends above US$1M revenue; verified), Kroko ASR (CC-BY-SA or €1M cap),
Google MedASR (gated, healthcare terms). SenseVoice, Paraformer and Fun-ASR use
a custom FunASR model licence: later, only after a legal read.

## Text-to-speech

| Model | Licence | Runner | Lowest tier | Good for | Verdict | Check |
|---|---|---|---|---|---|---|
| Kyutai Pocket TTS, no-cloning (100M) | Weights CC-BY-4.0, code MIT; no espeak-ng | sherpa-onnx | T1 | Default CPU TTS, 6–7 European languages, ~200 ms first audio (M4) | Add (Phase 5 default) | Verified |
| Kyutai Pocket TTS English micro (18.2M / 6.9M / 1.9M, 2026-10) | Same as Pocket TTS (draft) | sherpa-onnx (draft) | T0 | Fast English on weak machines | Add after check | Partly (GitHub README only) |
| Kokoro-82M | Apache-2.0; espeak-ng (GPL) for English fallback and some other languages | sherpa-onnx | T1 | High-quality English with the espeak fallback off | Add for English | Verified |
| ZONOS3-Mini | Apache-2.0 / MIT | official ggml server | T2 | 43 languages, 44.1 kHz, expressive | Add | Verified |
| Qwen3-TTS 0.6B / 1.7B | Apache-2.0 | ggml port or ONNX (draft) | T2 | Expressive, voice design, 10 languages | Add after runner check | Draft |
| MOSS-TTS Nano (100M) | draft | llama.cpp GGUF (draft) | T1 | Candidate T1 voice | Check | Draft |
| MeloTTS `zh_en` | MIT | sherpa-onnx | T0 | Chinese + English | Add | Draft |
| Supertonic 2 / 3 | OpenRAIL-M (use restrictions) | sherpa-onnx | T0 | Very fast | Later, after a legal read | Partly |
| Kitten TTS | Apache-2.0 weights, but its G2P needs espeak-ng | sherpa-onnx | T0 | Tiny | Later (GPL G2P) | Partly |
| Chatterbox | MIT, built-in watermark, repo archived | ONNX | T2 | Cloning with a watermark | Later | Draft |

Later, GPU only: CosyVoice3, Orpheus (gated, Llama licence), Sesame CSM (gated),
Dia, Kyutai TTS 1.6B, VibeVoice, VoxCPM.

Excluded (licence): Piper (repo now GPL-3.0, plus espeak-ng and mixed voice
licences), Fish Speech / OpenAudio S1–S2 (non-commercial or research licence),
F5-TTS, Spark-TTS, Voxtral-4B-TTS, ZipVoice/OmniVoice Emilia weights, OuteTTS 1B
(non-commercial weights), Higgs Audio v2 (100k user cap) and v3 (non-commercial),
IndexTTS, Kitten-TTS 2 1.7B and NeuTTS Nano (revenue caps), Zonos v0.1
(superseded by ZONOS3-Mini).

## Voice cloning (Voice pack, Phase 8: consent gate + watermark)

| Model | Lowest tier | Notes | Check |
|---|---|---|---|
| Kyutai Pocket TTS (cloning repo, gated on HF) | T1 | The only fast CPU cloner without GPL parts | Verified |
| ZONOS3-Mini | T2 | 43 languages, 44.1 kHz | Verified |
| Qwen3-TTS Base 0.6B / 1.7B | T2 | Clones from a 3 s sample, 10 languages | Draft |
| MOSS-TTS | T2–T3 | Multi-speaker dialogue | Draft |

None of these embed a watermark, so every cloned output goes through AudioSeal.

## Voice activity detection and turn detection

| Model | Licence | Runner | Lowest tier | Verdict | Check |
|---|---|---|---|---|---|
| Silero VAD v6.3 | MIT | sherpa-onnx | T0 | Add, default | Verified |
| FireRedVAD | Apache-2.0 | ONNX | T0 | Add, better at rejecting music | Draft |
| Pipecat Smart Turn v3.2 | BSD-2-Clause | ONNX | T0 | Add, for Realtime turn-taking | Draft |

Excluded: TEN VAD (Apache-2.0 plus a clause forbidding use that competes with
Agora; verified), LiveKit turn detector (licensed for LiveKit Agents only),
NVIDIA MarbleNet (NVIDIA licence, weaker).

## Speech enhancement

| Model | Licence | Runner | Lowest tier | Verdict | Check |
|---|---|---|---|---|---|
| GTCRN (536 KB) | MIT | sherpa-onnx | T0 | Add, 16 kHz | Partly |
| DPDFNet (8/16/48 kHz, 8–15 MB) | Apache-2.0 | sherpa-onnx | T1 | Add, streaming | Partly |
| DeepFilterNet3 (48 kHz) | MIT / Apache-2.0 | Rust (`libDF`) or ONNX | T1 | Add | Draft |
| MossFormer2 SE/SR 48K | Apache-2.0 | ONNX | T3 | Later, offline cleanup | Draft |

The roadmap's `Enhance` capability names DeepFilterNet3. DPDFNet already runs in
sherpa-onnx (the ORT runner), so it may be the cheaper first pick: decide by
bench (word error rate after denoise, and speed).

Excluded: Resemble Enhance (PyTorch only, GPU), FRCRN (superseded).

## Speaker diarization

Not a Melstride capability yet. It passes the scope rule (meeting transcripts serve
voice users), so it can be proposed for the roadmap.

| Model | Licence | Runner | Lowest tier | Verdict | Check |
|---|---|---|---|---|---|
| pyannote segmentation 3.0 + 3D-Speaker CAM++ | MIT (gated on HF) + Apache-2.0 | sherpa-onnx | T0 | Add | Draft |
| Nemotron-3-Diarization (up to 8 speakers, streaming) | OpenMDW-1.1 | NeMo-Speech.cpp | T1 | Add after runner check | Draft |
| MOSS-Transcribe-Diarize | Apache-2.0 | transcribe.cpp | T2 | Add | Partly |
| Sortformer v2.1 (4 speakers) | NVIDIA Open Model License | transcribe.cpp | T1 | Later | Partly |

Excluded: Rev Reverb diarization (non-production licence, though sherpa-onnx
ships it), DiariZen (non-commercial weights), pyannote precision (closed API).

## Watermarking

| Model | Licence | Notes | Verdict | Check |
|---|---|---|---|---|
| Meta AudioSeal v0.2 | MIT, code and weights | 16 kHz, streaming since 0.2. No official ONNX export: we export it | Add (Phase 5) | Verified |
| Sony SilentCipher | MIT | 44.1 kHz, for ZONOS3-Mini output | Later | Draft |

Excluded: Timbre Watermarking and audiowmark (GPL-3.0), WMCodec (no licence),
SynthID (closed).

## Starting defaults per tier

Draft picks; confirm each with `melstride bench` on a machine of that tier.

| Task | T0 | T1 | T2 | T3–T4 |
|---|---|---|---|---|
| Dictation (streaming) | Moonshine streaming tiny | Moonshine streaming small (English); Nemotron 3.5 streaming (multilingual) | Moonshine streaming medium | Voxtral Mini 4B Realtime |
| Transcription (files) | Whisper tiny/base | Parakeet TDT v3, Cohere Transcribe 2.0 Nano | Cohere Transcribe 2.0, Qwen3-ASR 1.7B | Cohere Transcribe 2.0 |
| Text-to-speech | Pocket TTS micro (English) | Pocket TTS, Kokoro (English) | ZONOS3-Mini | ZONOS3-Mini, Qwen3-TTS 1.7B |
| VAD | Silero VAD | Silero VAD | Silero VAD | Silero VAD |
| Enhancement | GTCRN | DPDFNet or DeepFilterNet3 | DPDFNet | DPDFNet, MossFormer2 offline |

## From candidate to registry entry

1. Read the LICENSE file and model card for both weights and code; record the
   licence and its URL in `manifest.toml`.
2. Run it through a real runner (transcribe.cpp, sherpa-onnx or ggml).
3. Measure it with `melstride bench` on a machine of the target tier and set
   `min_tier` from the result.
4. Pin every file by exact SHA-256 and byte size from either a pinned Hugging
   Face commit or (planned) an explicit versioned GitHub release asset URL.
   Because release tags can move, integrity relies on the pinned SHA-256 and
   size rather than assuming tag URLs never change.

## Main sources

- transcribe.cpp supported models: https://github.com/handy-computer/transcribe.cpp
- sherpa-onnx (v2.0.4): https://github.com/k2-fsa/sherpa-onnx
- OpenMDW-1.1 licence: https://openmdw.ai/license/1-1/
- Moonshine streaming: https://huggingface.co/moonshine-ai/moonshine-streaming-small
- Nemotron 3.5 ASR streaming: https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- Cohere Transcribe 2.0: https://huggingface.co/CohereLabs/cohere-transcribe-2.0
- Parakeet TDT 0.6B v3: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- Pocket TTS: https://huggingface.co/kyutai/pocket-tts-without-voice-cloning and https://github.com/kyutai-labs/pocket-tts
- Kokoro: https://huggingface.co/hexgrad/Kokoro-82M
- ZONOS3-Mini: https://github.com/Zyphra/ZONOS3-Mini
- Cactus Whistle: https://huggingface.co/Cactus-Compute/whistle
- Fish Audio Realtime1-mini: https://huggingface.co/fishaudio/realtime1-mini-thinker
- AudioSeal: https://github.com/facebookresearch/audioseal
- Silero VAD: https://github.com/snakers4/silero-vad
- TEN VAD licence: https://github.com/TEN-framework/ten-vad/blob/main/LICENSE
