"""Model conversion & quantization via optimum-intel Python API (no subprocess)."""
from __future__ import annotations

import argparse
from pathlib import Path

# int4 format shorthands -> (symmetric, group_size); group_size<=0 means per-channel
INT4_PRESETS = {
    "int4": (False, 128),
    "int4_symg128": (True, 128),
    "int4_symg64": (True, 64),
    "int4_symg32": (True, 32),
    "int4_g128": (False, 128),
    "int4_g64": (False, 64),
    "int4_g32": (False, 32),
}

DEFAULT_SPEECHT5_VOCODER = "microsoft/speecht5_hifigan"
POOLING_LOCAL = "1_Pooling/config.json"


def _hint(module: str) -> SystemExit:
    return SystemExit(
        f"Missing dependency: {module}. Install conversion extras first:\n"
        "  pip install 'optimum-intel[openvino]' onnx"
    )


def _pick_image_cls(model_id: str):
    """Select the right optimum-intel diffusion class from the model config.

    Diffusion repos are diffusers pipelines: their class lives in
    model_index.json (_class_name), not in a transformers AutoConfig.
    """
    name = ""
    try:
        import json
        from huggingface_hub import hf_hub_download
        index_path = hf_hub_download(model_id, "model_index.json")
        with open(index_path, encoding="utf-8") as f:
            name = json.load(f).get("_class_name", "")
    except Exception:
        pass
    if not name:
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(model_id)
            name = getattr(cfg, "_class_name", "") or ""
        except Exception:
            pass
    try:
        from optimum.intel import (
            OVFlux2KleinPipeline,
            OVFluxPipeline,
            OVLatentConsistencyModelPipeline,
            OVStableDiffusion3Pipeline,
            OVStableDiffusionPipeline,
            OVStableDiffusionXLPipeline,
        )
    except ImportError as e:
        raise _hint("optimum-intel") from e
    if "Flux2Klein" in name or "Flux2" in name:
        return OVFlux2KleinPipeline
    if "Flux" in name:
        return OVFluxPipeline
    if "StableDiffusion3" in name or "SD3" in name:
        return OVStableDiffusion3Pipeline
    if "StableDiffusionXL" in name or "SDXL" in name:
        return OVStableDiffusionXLPipeline
    if "LatentConsistency" in name:
        return OVLatentConsistencyModelPipeline
    return OVStableDiffusionPipeline


def _pick_lm_cls(kind: str, trust_remote_code: bool):
    try:
        if kind == "vlm":
            from optimum.intel import OVModelForVisualCausalLM as cls
        else:
            from optimum.intel import OVModelForCausalLM as cls
    except ImportError as e:
        raise _hint("optimum-intel") from e
    return cls


def _pick_tts_cls():
    """TTS model class; optimum-intel dispatches SpeechT5 vs Kokoro itself
    from the model config (model_type 'kokoro' / SpeechT5 architecture)."""
    try:
        from optimum.intel import OVModelForTextToSpeechSeq2Seq as cls
    except ImportError as e:
        raise _hint("optimum-intel") from e
    return cls


def _pick_embed_cls():
    try:
        from optimum.intel import OVModelForFeatureExtraction as cls
    except ImportError as e:
        raise _hint("optimum-intel") from e
    return cls


def _pick_asr_cls():
    """Whisper-style encoder/decoder speech models."""
    try:
        from optimum.intel import OVModelForSpeechSeq2Seq as cls
    except ImportError as e:
        raise _hint("optimum-intel") from e
    return cls


def _pick_rerank_cls():
    try:
        from optimum.intel import OVModelForSequenceClassification as cls
    except ImportError as e:
        raise _hint("optimum-intel") from e
    return cls


def _speech_library(model: str) -> str:
    """optimum-intel's library for a speech source: 'kokoro', 'qwen3_tts',
    'funasr' (SenseVoiceSmall / Fun-ASR) or 'transformers'."""
    try:
        from optimum.intel.utils.modeling_utils import \
            _infer_library_from_model_name_or_path
        return _infer_library_from_model_name_or_path(model) or "transformers"
    except ImportError:
        return "kokoro" if "kokoro" in model.lower() else "transformers"
    except Exception:  # optimum could not tell (e.g. a local dir without a config)
        return "transformers"


def _model_type(model: str) -> str:
    """config.json model_type of a model directory or HF repo, lowercased
    ('' when there is no config.json at all, e.g. the SenseVoiceSmall repo)."""
    try:
        import json
        if Path(model).is_dir():
            text = (Path(model) / "config.json").read_text(encoding="utf-8")
        else:
            from huggingface_hub import hf_hub_download
            text = Path(hf_hub_download(model, "config.json")).read_text(encoding="utf-8")
        return str(json.loads(text).get("model_type", "")).lower()
    except Exception:
        return ""


def _is_decoder_asr(model: str) -> bool:
    """Qwen3-ASR, Fun-ASR and SenseVoiceSmall: exported by optimum's own
    pipeline (funasr / qwen_asr code), unlike Whisper's seq2seq path."""
    return _model_type(model) == "qwen3_asr" or _speech_library(model) == "funasr"


def _copy_pooling_config(args: argparse.Namespace, out: Path) -> None:
    """Preserve the sentence-transformers pooling config next to the export.

    openvino-genai does not auto-detect pooling; 'ovtool embed' reads this
    file (pooling_mode_cls / pooling_mode_mean) and applies it. Multimodal
    (VL) embedders additionally need their image/video preprocessor configs,
    which EmbeddingPipeline reads for image inputs."""
    import shutil

    def fetch(name):
        local = Path(args.model) / name if Path(args.model).is_dir() else None
        if local is not None and local.is_file():
            return local
        try:
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(args.model, name))
        except Exception:
            return None

    src = fetch(POOLING_LOCAL)
    if src is not None and src.is_file():
        dst = out / POOLING_LOCAL
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Pooling config copied ({POOLING_LOCAL}).")
    else:
        print("No sentence-transformers 1_Pooling config found; 'ovtool embed' "
              "defaults to MEAN pooling (override with --pooling).")
    for pre in ("preprocessor_config.json", "video_preprocessor_config.json"):
        src = fetch(pre)
        if src is not None and src.is_file():
            shutil.copy2(src, out / pre)
            print(f"Preprocessor config copied ({pre}).")


def _copy_preprocessor_config(args: argparse.Namespace, out: Path) -> None:
    """Copy the audio preprocessor config next to an ASR export.

    GenAI builds the feature extractor from preprocessor_config.json and
    falls back to Whisper's 80 mel bands without it, so a 128-band model
    (whisper-large-v3, -turbo) then fails validation at the first conv layer."""
    import shutil

    local = Path(args.model) / "preprocessor_config.json"
    try:
        if local.is_file():
            src = local
        else:
            from huggingface_hub import hf_hub_download
            src = Path(hf_hub_download(args.model, "preprocessor_config.json"))
    except Exception:
        return
    shutil.copy2(src, out / src.name)
    print(f"Preprocessor config copied ({src.name}).")


def _compress_fp16_ir(xmls) -> None:
    """Apply OpenVINO fp16 weight compression in place (the same offline
    transformation optimum's .half() applies per model).

    On Windows the read model keeps the original .bin mapped, so the
    compressed model is serialized next to it and moved over the original.
    """
    import gc
    import os

    import openvino as ov
    from openvino._offline_transformations import (apply_moc_transformations,
                                                   compress_model_transformation)
    core = ov.Core()
    for xml in xmls:
        m = core.read_model(str(xml))
        apply_moc_transformations(m, cf=False)
        compress_model_transformation(m)
        tmp = xml.with_name(xml.stem + ".fp16.xml")
        ov.serialize(m, str(tmp))
        del m
        gc.collect()  # release the mapped original .bin before replacing it
        os.replace(tmp, xml)
        os.replace(tmp.with_suffix(".bin"), xml.with_suffix(".bin"))
        print(f"fp16 compression applied: {xml.name}")


def _run_convert_tts(args: argparse.Namespace, out: Path, quant_cfg) -> None:
    """Export a TTS model (SpeechT5 family or Kokoro) to OpenVINO IR.

    optimum-intel's from_pretrained(export=True) drops model_kwargs on the
    way to optimum's exporter, which the SpeechT5 path requires (vocoder);
    route through optimum's main_export directly, then apply the requested
    weight compression on the exported IRs.
    """
    try:
        from optimum.exporters.openvino import main_export
        from optimum.intel import OVConfig
    except ImportError as e:
        raise _hint("optimum-intel") from e

    # library inference handles the model_type-less Kokoro config
    library_name = _speech_library(args.model)
    kokoro, qwen3_tts = library_name == "kokoro", library_name == "qwen3_tts"
    if kokoro and not args.trust_remote_code:
        raise SystemExit("Kokoro export requires --trust-remote-code (custom "
                         "modeling code from the HF repo); the 'kokoro' pip "
                         "package is also needed at export time")
    # only SpeechT5 takes the HiFi-GAN vocoder
    model_kwargs = None if kokoro or qwen3_tts else {"vocoder": args.vocoder}
    main_export(model_name_or_path=args.model, output=str(out),
                task="text-to-audio", library_name=library_name,
                trust_remote_code=args.trust_remote_code,
                model_kwargs=model_kwargs,
                ov_config=OVConfig(dtype="fp32"))

    xmls = sorted(out.glob("openvino_*.xml"))
    if not xmls:
        raise SystemExit(f"TTS export produced no OpenVINO IR in {out}")
    if args.weight_format == "fp16":
        _compress_fp16_ir(xmls)
    elif quant_cfg is not None:  # int8 / int4 via optimum-intel (NNCF)
        _pick_tts_cls().from_pretrained(
            str(out), quantization_config=quant_cfg).save_pretrained(str(out))


def _run_convert_asr(args: argparse.Namespace, out: Path, quant_cfg) -> None:
    """Export a non-Whisper ASR model (Qwen3-ASR, Fun-ASR, SenseVoiceSmall).

    optimum's exporter picks the task, the model split and the tokenizer
    handling per family (SenseVoiceSmall ships a SentencePiece model instead
    of a transformers tokenizer), so route through it the way optimum-cli
    does, then apply the requested weight compression on the exported IRs.
    """
    try:
        from optimum.exporters.openvino import main_export
        from optimum.intel import OVConfig
    except ImportError as e:
        raise _hint("optimum-intel") from e
    if not args.trust_remote_code:
        raise SystemExit("Qwen3-ASR / Fun-ASR / SenseVoice export requires "
                         "--trust-remote-code (the model code comes from the "
                         "'qwen-asr' / 'funasr' packages)")
    # optimum cannot infer the task from a local directory; the funasr branch
    # still can (SenseVoice: CTC, Fun-ASR: the -with-past task)
    library = _speech_library(args.model)
    main_export(model_name_or_path=args.model, output=str(out),
                task="auto" if library == "funasr" else "automatic-speech-recognition",
                library_name=library,
                trust_remote_code=True, ov_config=OVConfig(dtype="fp32"),
                convert_tokenizer=True)  # SenseVoice's detokenizer IR comes from here

    xmls = sorted(p for p in out.glob("openvino_*.xml")
                  if p.stem not in ("openvino_tokenizer", "openvino_detokenizer"))
    if not xmls:
        raise SystemExit(f"ASR export produced no OpenVINO IR in {out}")
    if args.weight_format == "fp16":
        _compress_fp16_ir(xmls)
    elif quant_cfg is not None:
        _compress_weights_ir(xmls, quant_cfg)


def _compress_weights_ir(xmls, quant_cfg) -> None:
    """Weight-only NNCF compression of already exported IRs (int8, per channel).

    optimum-intel's post-export quantization loads the model through its
    seq2seq class, which does not know the file layouts of the GenAI 2026.5
    ASR families, so each IR is compressed directly instead."""
    import gc
    import os

    if quant_cfg.bits != 8:
        raise SystemExit("only fp16 / fp32 / int8 are supported for this model family")
    try:
        import nncf
        import openvino as ov
    except ImportError as e:
        raise _hint("optimum-intel") from e

    core = ov.Core()
    mode = nncf.CompressWeightsMode.INT8_SYM if quant_cfg.sym \
        else nncf.CompressWeightsMode.INT8_ASYM
    for xml in xmls:
        compressed = nncf.compress_weights(core.read_model(str(xml)), mode=mode)
        tmp = xml.with_name(xml.stem + ".int8.xml")
        ov.serialize(compressed, str(tmp))
        del compressed
        gc.collect()  # release the mapped original .bin before replacing it
        os.replace(tmp, xml)
        os.replace(tmp.with_suffix(".bin"), xml.with_suffix(".bin"))
        print(f"int8 compression applied: {xml.name}")


def _build_quant_cfg(args: argparse.Namespace):
    """Return an OVWeightQuantizationConfig or None (fp32/fp16 passthrough).

    Models saved via OpenVINO serialize with compress_to_fp16=True by default,
    so 'fp16' needs no extra step; fp32 is only meaningful as 'skip quantization'.
    """
    if args.weight_format == "fp32":
        return None
    if args.weight_format == "fp16":
        return None
    try:
        from optimum.intel import OVWeightQuantizationConfig
    except ImportError as e:
        raise _hint("optimum-intel") from e

    if args.weight_format == "int8":
        return OVWeightQuantizationConfig(bits=8)
    sym, group_size = INT4_PRESETS[args.weight_format]
    if args.sym:
        sym = True
    if args.asym:
        sym = False
    if args.group_size is not None:
        group_size = args.group_size
    kwargs = dict(bits=4, sym=sym, group_size=group_size,
                  ratio=args.ratio if args.ratio is not None else 1.0)
    if args.awq:
        # text models calibrate on wikitext2; visual-language models need a
        # multimodal dataset (textvqa) plus an explicit processor for the
        # calibration builder
        default_awq_dataset = "textvqa" if args.kind == "vlm" else "wikitext2"
        kwargs.update(quant_method="awq",
                      dataset=args.dataset or default_awq_dataset)
        if args.kind == "vlm":
            kwargs["processor"] = args.model
    elif args.dataset:
        kwargs.update(dataset=args.dataset)
    return OVWeightQuantizationConfig(**kwargs)


def _save_tokenizer(args: argparse.Namespace, out: Path, subdir: str | None = None,
                    src_subfolder: str | None = None) -> None:
    """Convert & save the HF tokenizer into OpenVINO tokenizer IR + copy configs.

    openvino_genai pipelines (LLM/VLM and diffusion alike) require
    openvino_tokenizer.xml for prompt encoding. Diffusion pipelines expect it
    inside the `tokenizer/` component subfolder (GenAI derives the path from
    text_encoder -> tokenizer); LLM/VLM expect it at the model root. SDXL-class
    pipelines carry a second encoder whose tokenizer GenAI resolves as
    text_encoder_2 -> tokenizer_2, so pass src_subfolder="tokenizer_2".
    """
    target = out / subdir if subdir else out
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise _hint("transformers") from e
    import openvino as ov

    tok = None
    last_err = None
    # prefer the original model repo (a tokenizer saved by tiktoken-backed
    # transformers can produce a broken tokenizer.json that encodes to []),
    # then the export dir layouts
    candidates = [args.model, out / "tokenizer", target, out]
    for src in candidates:
        try:
            if src_subfolder and src == args.model:
                cand = AutoTokenizer.from_pretrained(
                    str(src), subfolder=src_subfolder,
                    trust_remote_code=args.trust_remote_code)
            else:
                cand = AutoTokenizer.from_pretrained(
                    str(src), trust_remote_code=args.trust_remote_code)
            probe = cand.encode("hello")
            if not probe:
                raise ValueError(f"tokenizer from {src} encodes to empty ids (broken)")
            tok = cand
            break
        except Exception as e:
            last_err = e
    if tok is None:
        print(f"Warning: no usable tokenizer found ({last_err}); skipping tokenizer conversion.")
        return
    target.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(target)  # HF tokenizer configs incl. chat template
    try:
        from openvino_tokenizers import convert_tokenizer
        try:
            result = convert_tokenizer(tok, with_detokenizer=True, streaming_detokenizer=True)
        except Exception:
            result = convert_tokenizer(tok, with_detokenizer=True)
        if isinstance(result, tuple):
            tok_model, detok_model = result
            ov.serialize(tok_model, str(target / "openvino_tokenizer.xml"),
                         str(target / "openvino_tokenizer.bin"))
            ov.serialize(detok_model, str(target / "openvino_detokenizer.xml"),
                         str(target / "openvino_detokenizer.bin"))
        else:
            ov.serialize(result, str(target / "openvino_tokenizer.xml"),
                         str(target / "openvino_tokenizer.bin"))
        print("OpenVINO tokenizer saved.")
    except ImportError:
        print("Warning: openvino-tokenizers not installed; "
              "pip install openvino-tokenizers for streaming inference.")
    except Exception as e:
        print(f"Warning: tokenizer conversion failed ({e}); "
              "generation may fall back to HF tokenizer configs.")


def _save_processor(args: argparse.Namespace, out: Path) -> None:
    """VLMs additionally need the image processor / processor configs."""
    try:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
        proc.save_pretrained(out)
    except Exception as e:
        print(f"Warning: processor save failed ({e})")
    # GenAI pipelines require a chat template; base-model repos (e.g.
    # google/gemma-4-E2B) sometimes ship none — surface it instead of failing
    # at inference time
    try:
        import json
        has_template = (out / "chat_template.jinja").exists()
        if not has_template:
            tc = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
            has_template = bool(tc.get("chat_template"))
        if not has_template:
            print("Warning: no chat template in the export (base models often ship "
                  "none); GenAI chat/VLM inference needs one — copy "
                  "chat_template.jinja from an -it sibling repo into the model dir.")
    except (OSError, ValueError):
        pass


def _relax_stale_version_guards() -> None:
    """optimum-intel 2.1.0 pins stale MAX_TRANSFORMERS_VERSION guards on some
    newer architectures (e.g. the qwen3-vl text decoder and the qwen2_vl
    vision config are pinned to 5.0 while the rest of the stack supports
    5.2+), blocking export on perfectly capable transformers versions. Relax
    those pins for the families verified to export and run; the exporter still
    validates the traced model itself."""
    try:
        from optimum.exporters.openvino import model_configs as ov_configs
    except ImportError:
        return
    for name in dir(ov_configs):
        if ("Qwen3" in name or "Qwen2_5_VL" in name or "Qwen2VL" in name) \
                and "Config" in name:
            cls = getattr(ov_configs, name)
            if getattr(cls, "MAX_TRANSFORMERS_VERSION", None):
                try:
                    cls.MAX_TRANSFORMERS_VERSION = None
                except Exception:
                    pass


def _export_tip(error: Exception) -> str:
    """The hint appended to a failed generic export."""
    if "requires accelerate" in str(error):
        # repos that store FP8 weights (e.g. Ministral-3) cannot load without it
        return ("Tip: this repo stores FP8 weights — the export needs the accelerate "
                "package (pip install -e \".[convert]\" installs it).")
    return ("Tip: try adding --trust-remote-code for custom models, "
            "or a different --weight-format.")


def run_convert(args: argparse.Namespace) -> None:
    if args.kind in ("vlm", "embed"):
        _relax_stale_version_guards()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    quant_cfg = _build_quant_cfg(args)

    print(f"Exporting {args.model!r} ({args.kind}) -> {out} "
          f"[weight-format={args.weight_format}] ...")
    if args.kind == "tts":
        _run_convert_tts(args, out, quant_cfg)
        if "kokoro" in args.model.lower():
            # Kokoro phonemizes via its own G2P (misaki/espeak-ng), no tokenizer
            print("Kokoro export: no tokenizer conversion needed "
                  "(phonemization runs inside GenAI).")
        else:
            _save_tokenizer(args, out)  # SpeechT5 needs openvino_tokenizer.xml
        print(f"\nDone. OpenVINO IR written to: {out.resolve()}")
        print(f"Run inference with: ovtool tts -m {out}")
        return

    if args.kind == "asr" and _is_decoder_asr(args.model):
        _run_convert_asr(args, out, quant_cfg)
        # SenseVoiceSmall is a CTC model: no tokenizer IR exists or is needed
        ctc = _model_type(str(out)) == "sense_voice"
        if not ctc and not (out / "openvino_tokenizer.xml").exists():
            _save_tokenizer(args, out)  # only when the exporter did not convert it
        print(f"\nDone. OpenVINO IR written to: {out.resolve()}")
        print(f"Run inference with: ovtool asr -m {out}")
        return

    load_kwargs = dict(
        export=True,
        quantization_config=quant_cfg,
        trust_remote_code=args.trust_remote_code,
        use_cache=True,
    )
    if quant_cfg is None:
        # CRITICAL: optimum's exporter auto-quantizes every submodel >=1B
        # parameters to int8_asym when no quantization_config is given
        # (_apply_model_size_based_quantization). Disable it for fp16/fp32.
        load_kwargs["load_in_8bit"] = False

    if args.kind == "image":
        cls = _pick_image_cls(args.model)
        load_kwargs.pop("use_cache", None)
    elif args.kind == "embed":
        cls = _pick_embed_cls()
        load_kwargs.pop("use_cache", None)
    elif args.kind == "asr":
        cls = _pick_asr_cls()
        load_kwargs.pop("use_cache", None)
    elif args.kind == "rerank":
        cls = _pick_rerank_cls()
        load_kwargs.pop("use_cache", None)
    else:
        cls = _pick_lm_cls(args.kind, args.trust_remote_code)

    try:
        model = cls.from_pretrained(args.model, **load_kwargs)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Export failed: {e}\n{_export_tip(e)}") from e

    if quant_cfg is None and args.weight_format == "fp16":
        # load_in_8bit=False saved the exported (bf16) weights uncompressed;
        # apply the FP16 compression transformation explicitly
        model.half()

    # optimum-intel saves the model + configs; we add the converted tokenizer
    model.save_pretrained(out)
    if args.kind == "image":
        _save_tokenizer(args, out, subdir="tokenizer")
        # SDXL carries two text encoders, SD3.x three (CLIP-L + CLIP-G + T5);
        # GenAI maps text_encoder_N -> tokenizer_N, so each needs its own IR
        for extra in sorted(out.glob("tokenizer_*")):
            if extra.is_dir():
                _save_tokenizer(args, out, subdir=extra.name,
                                src_subfolder=extra.name)
    else:
        _save_tokenizer(args, out)
        if args.kind == "embed":
            _copy_pooling_config(args, out)
        if args.kind == "asr":
            _copy_preprocessor_config(args, out)
    if args.kind == "vlm":
        _save_processor(args, out)
    print(f"\nDone. OpenVINO IR written to: {out.resolve()}")
    print("Run inference with: ovtool " +
          {"llm": "chat", "vlm": "vlm", "image": "image",
           "embed": "embed", "rerank": "rerank", "asr": "asr"}[args.kind] +
          f" -m {out}")


def add_convert_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("convert", help="Convert a HF model to OpenVINO IR with optional quantization",
                       description="Convert/quantize a Hugging Face model with optimum-intel. "
                                   "Examples:\n"
                                   "  ovtool convert llm Qwen/Qwen3-0.6B -o ./qwen3-06b-int4\n"
                                   "  ovtool convert vlm openbmb/MiniCPM-V-2_6 -m ./minicpmv-int4 --weight-format int4 --sym\n"
                                   "  ovtool convert image stabilityai/sd-turbo -m ./sd-turbo-ir --weight-format int8\n"
                                   "  ovtool convert tts microsoft/speecht5_tts -o ./speecht5-fp16\n"
                                   "  ovtool convert tts hexgrad/Kokoro-82M --trust-remote-code -o ./kokoro\n"
                                   "  ovtool convert embed BAAI/bge-small-en-v1.5 -o ./bge-small\n"
                                   "  ovtool convert rerank BAAI/bge-reranker-v2-m3 -o ./bge-reranker",
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["llm", "vlm", "image", "tts", "embed", "rerank",
                                    "asr"],
                   help="Model family")
    p.add_argument("model", help="Hugging Face model id or local path")
    p.add_argument("-o", "--output", default=None, help="Output dir (default: ./<basename>-<wf>)")
    p.add_argument("--weight-format", default=None,
                   choices=["fp32", "fp16", "int8"] + list(INT4_PRESETS),
                   help="Weight compression format (default int4; tts/embed/rerank default to fp16)")
    p.add_argument("--ratio", type=float, default=None, help="int4 compression ratio, 0.1-1.0 (default 1.0)")
    p.add_argument("--group-size", type=int, default=None, help="int4 group size (default 128; -1 = per-channel)")
    p.add_argument("--sym", action="store_true", help="Force symmetric quantization (recommended for NPU)")
    p.add_argument("--asym", action="store_true", help="Force asymmetric quantization (better CPU/GPU accuracy)")
    p.add_argument("--awq", action="store_true", help="Enable AWQ (activation-aware weight quantization)")
    p.add_argument("--dataset", default=None, help="Calibration dataset (default wikitext2 when AWQ on)")
    p.add_argument("--vocoder", default=DEFAULT_SPEECHT5_VOCODER,
                   help="tts (SpeechT5) only: HiFi-GAN vocoder model id "
                        f"(default {DEFAULT_SPEECHT5_VOCODER})")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="Allow custom modeling code from the HF repo")

    def _set_output(args):
        if args.weight_format is None:
            # small quantization-sensitive families keep fp16 by default
            args.weight_format = "fp16" \
                if args.kind in ("tts", "embed", "rerank", "asr") else "int4"
        if args.output is None:
            base = args.model.rstrip("/").split("/")[-1]
            args.output = f"./{base}-{args.weight_format}"
    p.set_defaults(func=run_convert, hook=_set_output)
