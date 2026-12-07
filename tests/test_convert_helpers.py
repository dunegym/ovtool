"""convert parser defaults (per-kind weight formats, output naming) and the
quantization-config builder (optimum-intel required only for the latter)."""
from __future__ import annotations

import argparse

import pytest

from ovtool.convert import INT4_PRESETS, add_convert_parser


def parse_convert(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    add_convert_parser(sub)
    args = parser.parse_args(["convert"] + argv)
    args.hook(args)
    return args


@pytest.mark.parametrize("kind,default_wf", [
    ("llm", "int4"), ("vlm", "int4"),
    ("tts", "fp16"), ("embed", "fp16"), ("rerank", "fp16"), ("asr", "fp16"),
])
def test_default_weight_format_per_kind(kind, default_wf):
    args = parse_convert([kind, "Qwen/Qwen3-0.6B"])
    assert args.weight_format == default_wf
    assert args.output == f"./Qwen3-0.6B-{default_wf}"


def test_explicit_output_and_format_respected():
    args = parse_convert(["llm", "Qwen/Qwen3-0.6B", "-o", "out", "--weight-format", "int8"])
    assert args.output == "out" and args.weight_format == "int8"


def test_trailing_slash_repo_name():
    args = parse_convert(["llm", "Qwen/Qwen3-0.6B/"])
    assert args.output == "./Qwen3-0.6B-int4"


def test_every_int4_preset_is_a_valid_choice():
    for preset in INT4_PRESETS:
        args = parse_convert(["llm", "X", "--weight-format", preset])
        assert args.weight_format == preset


# ---------------- _build_quant_cfg (needs optimum-intel) ---------------- #

def build_cfg(args):
    pytest.importorskip("optimum.intel")   # only these tests need the extra
    from ovtool.convert import _build_quant_cfg
    return _build_quant_cfg(args)


def quant_args(**kw):
    base = dict(weight_format="int4", sym=False, asym=False, awq=False,
                dataset=None, ratio=None, group_size=None, kind="llm",
                model="Qwen/Qwen3-0.6B")
    base.update(kw)
    return argparse.Namespace(**base)


def test_fp32_and_fp16_skip_quantization():
    assert build_cfg(quant_args(weight_format="fp32")) is None
    assert build_cfg(quant_args(weight_format="fp16")) is None


def test_int8_config():
    assert build_cfg(quant_args(weight_format="int8")).bits == 8


def test_int4_preset_and_overrides():
    cfg = build_cfg(quant_args())
    assert (cfg.bits, cfg.sym, cfg.group_size, cfg.ratio) == (4, False, 128, 1.0)
    cfg = build_cfg(quant_args(weight_format="int4_symg64"))
    assert (cfg.sym, cfg.group_size) == (True, 64)
    assert build_cfg(quant_args(sym=True)).sym is True
    assert build_cfg(quant_args(weight_format="int4_symg128", asym=True)).sym is False
    assert build_cfg(quant_args(group_size=64)).group_size == 64
    assert build_cfg(quant_args(ratio=0.5)).ratio == 0.5


def test_awq_calibration_datasets():
    cfg = build_cfg(quant_args(awq=True))
    assert cfg.quant_method == "awq" and cfg.dataset == "wikitext2"
    cfg = build_cfg(quant_args(awq=True, kind="vlm", model="X/Y"))
    assert cfg.dataset == "textvqa" and cfg.processor == "X/Y"
    cfg = build_cfg(quant_args(awq=True, dataset="c4"))
    assert cfg.dataset == "c4"


# ---------------- _relax_stale_version_guards (needs optimum-intel) ---------------- #

def test_version_guard_relax_reaches_qwen2_vl():
    """optimum-intel <= 2.2.0 pins Qwen2VLOpenVINOConfig to transformers <= 5.0
    (2.3.0 dropped the pin); the relax used to match only Qwen3* / Qwen2_5_VL,
    so 'convert vlm' refused Qwen2-VL. Plant the pin so both are covered."""
    pytest.importorskip("optimum.intel")
    from optimum.exporters.openvino import model_configs

    from ovtool.convert import _relax_stale_version_guards
    cls = getattr(model_configs, "Qwen2VLOpenVINOConfig", None)
    if cls is None:
        pytest.skip("Qwen2VLOpenVINOConfig not in this optimum-intel")
    saved = getattr(cls, "MAX_TRANSFORMERS_VERSION", None)
    try:
        cls.MAX_TRANSFORMERS_VERSION = "5.0"
        _relax_stale_version_guards()
        assert getattr(cls, "MAX_TRANSFORMERS_VERSION", None) is None
    finally:
        cls.MAX_TRANSFORMERS_VERSION = saved


# ---------------- ASR export helpers ---------------- #

def test_copy_preprocessor_config(tmp_path):
    """GenAI reads the mel-band count from preprocessor_config.json and falls
    back to 80 without it, so a 128-band Whisper must ship the file."""
    import json

    from ovtool.convert import _copy_preprocessor_config
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    args = argparse.Namespace(model=str(src))
    _copy_preprocessor_config(args, out)  # nothing to copy, nothing to fail
    assert not list(out.iterdir())
    (src / "preprocessor_config.json").write_text('{"feature_size": 128}', encoding="utf-8")
    _copy_preprocessor_config(args, out)
    copied = json.loads((out / "preprocessor_config.json").read_text(encoding="utf-8"))
    assert copied["feature_size"] == 128


def test_is_decoder_asr_by_model_type(tmp_path):
    """Whisper keeps the seq2seq export path; Qwen3-ASR goes through
    optimum's own exporter."""
    from ovtool.convert import _is_decoder_asr
    d = tmp_path / "m"
    d.mkdir()
    assert not _is_decoder_asr(str(d))
    (d / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    assert not _is_decoder_asr(str(d))
    (d / "config.json").write_text('{"model_type": "qwen3_asr"}', encoding="utf-8")
    assert _is_decoder_asr(str(d))


def test_export_tip_names_the_missing_package_for_fp8_sources():
    """Ministral-3 stores FP8 weights; transformers then refuses to load them
    without accelerate, which the generic --trust-remote-code tip misses."""
    from ovtool.convert import _export_tip
    fp8 = ValueError("Loading an FP8 quantized model requires accelerate "
                     "(`pip install accelerate`)")
    assert "accelerate" in _export_tip(fp8)
    assert "--trust-remote-code" not in _export_tip(fp8)
    other = _export_tip(RuntimeError("Unsupported architecture foo"))
    assert "--trust-remote-code" in other and "accelerate" not in other
