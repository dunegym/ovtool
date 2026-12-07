"""Speech recognition (ASR) via openvino_genai.ASRPipeline / WhisperPipeline.

Supports the ASR families of openvino-genai: Whisper exports ('convert asr':
WhisperPipeline on older releases) and, on GenAI 2026.5+, the decoder ASR
models the same ASRPipeline runs — Qwen3-ASR, Fun-ASR and the CTC model
SenseVoiceSmall. Audio is read from a WAV file (any sample rate, mono or
stereo; stdlib wave module), downmixed to mono and linearly resampled to
16 kHz float32 — the format the pipelines expect.
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

# registers the openvino_tokenizers custom-op extension with the runtime
import openvino_tokenizers  # noqa: F401

TARGET_RATE = 16000

# config.json model_type values of the non-Whisper ASR families; a Whisper
# export has no entry here and is recognised by its encoder + decoder IR pair
ASR_FAMILIES = ("qwen3_asr", "fun_asr", "sense_voice")

# --language values per family: Whisper wants the wrapped token ('<|zh|>'),
# SenseVoiceSmall the code of its lid_dict ('zh'), the decoder ASR families
# (Qwen3-ASR, Fun-ASR) the English name ('Chinese')
LANGUAGE_NAMES = {
    "zh": "Chinese", "yue": "Cantonese", "en": "English", "ja": "Japanese",
    "ko": "Korean", "de": "German", "fr": "French", "es": "Spanish",
    "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "it": "Italian",
    "id": "Indonesian", "vi": "Vietnamese", "th": "Thai", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish", "da": "Danish",
    "fi": "Finnish", "pl": "Polish", "cs": "Czech", "fil": "Filipino",
    "fa": "Persian", "el": "Greek", "ro": "Romanian",
}


def read_wav_16k_mono(path: str) -> tuple[np.ndarray, int]:
    """WAV file -> (float32 mono samples in [-1, 1], original sample rate).

    16-bit PCM and 32-bit float WAVs are accepted; any channel count is
    averaged down to mono; rates other than 16 kHz are linearly resampled
    (adequate for mel-spectrogram front-ends like Whisper's)."""
    with wave.open(str(path), "rb") as w:
        nch, sw, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(frames, dtype=np.float32).copy()
    else:
        raise SystemExit(f"unsupported WAV sample width {sw * 8} bit "
                         f"(16-bit PCM or 32-bit float expected): {path}")
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    if rate != TARGET_RATE:
        x = np.linspace(0.0, data.size / rate, num=data.size, endpoint=False)
        xi = np.linspace(0.0, data.size / rate,
                         num=int(data.size * TARGET_RATE / rate), endpoint=False)
        data = np.interp(xi, x, data).astype(np.float32)
    return np.clip(data, -1.0, 1.0), rate


def _language_token(language: str) -> str:
    """Whisper language the way GenAI resolves it: '<|zh|>'. lang_to_id comes
    from generation_config.json with the wrapped tokens as keys; plain codes
    are only accepted from GenAI 2026.4 on, so a bare 'zh' fails on 2026.3.1."""
    lang = language.strip().lower()
    if lang.startswith("<|") and lang.endswith("|>"):
        lang = lang[2:-2].strip()
    return f"<|{lang}|>"


def _language_name(language: str) -> str:
    """Language for the decoder ASR families, which take the English name
    ('Chinese'); anything that is not a known code is passed through as written."""
    language = language.strip()
    return LANGUAGE_NAMES.get(language.lower(), language)


def detect_asr_family(model_dir: str) -> str:
    """'whisper' (the default) or the config.json model_type of another ASR
    family the pipeline runs ('qwen3_asr', 'fun_asr', 'sense_voice')."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        model_type = str(cfg.get("model_type", "")).lower()
    except (OSError, ValueError):
        return "whisper"
    return model_type if model_type in ASR_FAMILIES else "whisper"


def _open_pipeline(ovgenai, model: str, device: str, opts: dict, family: str = "whisper"):
    """ASRPipeline where available; WhisperPipeline on older GenAI (Whisper
    only — the other families need the GenAI 2026.5 ASRPipeline)."""
    cls = getattr(ovgenai, "ASRPipeline", None)
    if cls is None:
        if family != "whisper":
            raise SystemExit(f"{family} transcription needs openvino-genai >= 2026.5 "
                             "(ASRPipeline); this release only runs Whisper")
        cls = ovgenai.WhisperPipeline
    return cls(model, device, **({"config": opts} if opts else {}))


def _supports_property(device: str, prop: str) -> bool:
    try:
        from .devices import get_core
        return prop in {k.upper() for k in
                        get_core().get_property(device, "SUPPORTED_PROPERTIES")}
    except Exception:  # meta / compound devices expose no such list
        return False


def _runtime_options(args: argparse.Namespace, family: str, device: str) -> dict:
    """--opt runtime options plus the defaults a family needs. SenseVoice
    collapses to an empty transcript on GPUs that execute f32 graphs in reduced
    precision (the default performance mode), so ask for accurate execution
    there unless --opt already sets the hint."""
    from .llm import compile_options
    opts = compile_options(args)
    # the runtime only accepts the property name in upper case
    for key in [k for k in opts if k.upper() == "EXECUTION_MODE_HINT" and k.islower()]:
        opts["EXECUTION_MODE_HINT"] = opts.pop(key)
    if family == "sense_voice" and _supports_property(device, "EXECUTION_MODE_HINT") \
            and not any(k.upper() == "EXECUTION_MODE_HINT" for k in opts):
        opts["EXECUTION_MODE_HINT"] = "ACCURACY"
    return opts


def run_asr(args: argparse.Namespace) -> None:
    import time

    import openvino_genai as ovgenai

    from .devices import resolve_device

    device = resolve_device(args.device)
    family = detect_asr_family(args.model)
    audio, src_rate = read_wav_16k_mono(args.audio)
    print(f"[ovtool] transcribing {args.audio} "
          f"({audio.size / TARGET_RATE:.1f}s audio, {src_rate} Hz source) "
          f"on {device} ({family}) ...")

    pipe = _open_pipeline(ovgenai, args.model, device,
                          _runtime_options(args, family, device), family)
    gen_kwargs = {}
    if args.language:
        if family == "whisper":
            gen_kwargs["language"] = _language_token(args.language)
        elif family == "sense_voice":  # lid_dict keys: zh / en / yue / ja / ko / auto
            gen_kwargs["language"] = args.language.strip().lower()
        else:
            gen_kwargs["language"] = _language_name(args.language)
    if family == "whisper":
        if args.task:
            gen_kwargs["task"] = args.task
        if args.initial_prompt:
            gen_kwargs["initial_prompt"] = args.initial_prompt
        if args.timestamps:
            gen_kwargs["return_timestamps"] = True
    else:
        dropped = [name for name, on in (("--task", args.task),
                                         ("--timestamps", args.timestamps)) if on]
        if args.initial_prompt:
            if family == "qwen3_asr":
                gen_kwargs["context"] = args.initial_prompt
            else:
                dropped.append("--initial-prompt")
        if args.itn:
            if family == "sense_voice":
                gen_kwargs["use_itn"] = True
            else:
                dropped.append("--itn")
        if dropped:
            print(f"[ovtool] warning: {' '.join(dropped)} do not apply to a {family} "
                  f"model; ignoring")
    t0 = time.time()
    result = pipe.generate(audio.tolist(), **gen_kwargs)
    elapsed = time.time() - t0

    text = result.texts[0] if getattr(result, "texts", None) else str(result)
    print(text.strip())
    lang = getattr(result, "language", "")
    if lang:
        print(f"[ovtool] detected language: {lang}")
    chunks = getattr(result, "chunks", None)
    if args.timestamps and chunks:
        # chunks is one inner list per batch item; take the first
        flat = chunks[0] if isinstance(chunks[0], (list, tuple)) else chunks

        def part(chunk, name):
            v = getattr(chunk, name)
            return v() if callable(v) else v  # exposed as method or property

        for c in flat:
            print(f"  [{part(c, 'start_ts'):7.2f} -> {part(c, 'end_ts'):7.2f}] "
                  f"{part(c, 'text').strip()}")
    if args.stats:
        dur = audio.size / TARGET_RATE
        print(f"[stats] audio {dur:.1f}s transcribed in {elapsed:.1f}s "
              f"({dur / max(elapsed, 1e-9):.2f}x realtime)")


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("asr", help="Speech recognition (Whisper / Qwen3-ASR / SenseVoice)",
                       description="Transcribe a WAV file with a converted ASR model "
                                   "(Whisper family; Qwen3-ASR / SenseVoice on GenAI 2026.5+).\n"
                                   "Examples:\n"
                                   "  ovtool convert asr openai/whisper-small -o ./whisper-small-fp16\n"
                                   "  ovtool asr -m ./whisper-small-fp16 -d CPU recording.wav\n"
                                   "  ovtool asr -m ./whisper-small -d GPU zh.wav --language zh --timestamps\n"
                                   "  ovtool asr -m ./whisper-small -d CPU jp.wav --task translate  # to English\n"
                                   "  ovtool asr -m ./sensevoice-small -d GPU zh.wav --language zh --itn",
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--model", required=True,
                   help="Model directory (OpenVINO IR from 'convert asr')")
    p.add_argument("-d", "--device", default="CPU",
                   help="Inference device (default CPU)")
    p.add_argument("audio", help="WAV file (any rate, mono or stereo; 16-bit PCM "
                                 "or 32-bit float)")
    p.add_argument("--language", default=None,
                   help="Spoken language (e.g. zh, en); default: detect. Whisper: forced "
                        "for multilingual models; Qwen3-ASR / Fun-ASR: passed as the English "
                        "name (zh -> Chinese)")
    p.add_argument("--task", choices=["transcribe", "translate"], default=None,
                   help="Whisper: translate renders the transcript into English "
                        "(multilingual models only)")
    p.add_argument("--initial-prompt", default=None,
                   help="Whisper: previous-transcript style/hotword hint for the first "
                        "window; Qwen3-ASR: system context prepended to the request")
    p.add_argument("--timestamps", action="store_true",
                   help="Whisper: print segment-level timestamps")
    p.add_argument("--itn", action="store_true",
                   help="SenseVoiceSmall: enable inverse text normalization "
                        "(numbers, dates and symbols written out)")
    p.add_argument("--opt", action="append", metavar="KEY=VALUE",
                   help="Runtime option, e.g. --opt perf_mode=THROUGHPUT (repeatable)")
    p.add_argument("--stats", action="store_true", help="Print speed stats")
    p.set_defaults(func=run_asr)
