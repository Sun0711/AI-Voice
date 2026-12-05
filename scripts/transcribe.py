# -*- coding: utf-8 -*-
"""transcribe.py — 把音频/视频里的人声转成文字（可带时间戳）。

用法：
    python scripts/transcribe.py 录音.mp3
    python scripts/transcribe.py 视频.mp4 --json out.json
    python scripts/transcribe.py 录音.wav --model medium --device cuda

设计要点（血的教训）：
  1. 先用声学量判断「有没有人声」，再转写。Whisper 在无语音音轨上会
     幻觉出通顺的假字幕，且不同时间窗会输出完全相同的句子。
  2. 默认开 VAD；关掉 VAD 强制出字只用于对照实验。
  3. 模型缓存在 D:\\AI-Voice\\models，不写 C 盘用户目录。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voicekit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# 让 ctranslate2 找得到 CUDA 12 运行库（torch 装的是 CUDA 13，名字对不上）
def _register_cuda_dlls() -> list[str]:
    added: list[str] = []
    try:
        import nvidia
        base = Path(nvidia.__file__).parent
        for d in base.rglob("bin"):
            if any(d.glob("*.dll")):
                os.add_dll_directory(str(d))
                added.append(str(d))
    except Exception:
        pass
    return added


def to_simplified(text: str) -> str:
    """繁转简（可选）。Whisper 听到台湾口音常输出繁体，需要简体时传 --simplify。"""
    try:
        from zhconv import convert
        return convert(text, "zh-cn")
    except Exception:
        return text


def transcribe(
    media: str,
    model_size: str = "medium",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str | None = "zh",
    vad: bool = True,
    simplify: bool = False,
    initial_prompt: str | None = None,
    _loaded_model=None,
) -> dict:
    _register_cuda_dlls()
    from faster_whisper import WhisperModel

    MODELS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if _loaded_model is not None:
        model = _loaded_model
        load_s = 0.0
    else:
        model = WhisperModel(
            voicekit.resolve_model(model_size),
            device=device,
            compute_type=compute_type,
            download_root=str(MODELS),
        )
        load_s = time.time() - t0

    t0 = time.time()
    segments, info = model.transcribe(
        media,
        language=language,
        beam_size=5,
        vad_filter=vad,
        initial_prompt=initial_prompt,
        vad_parameters={"min_silence_duration_ms": 500} if vad else None,
    )
    segs = list(segments)
    asr_s = time.time() - t0

    conv = to_simplified if simplify else (lambda t: t)
    return {
        "media": str(media),
        "model": f"{model_size}/{device}/{compute_type}",
        "language": info.language,
        "duration_s": round(info.duration, 2),
        "load_s": round(load_s, 2),
        "asr_s": round(asr_s, 2),
        "rtf": round(asr_s / info.duration, 3) if info.duration else None,
        "vad": vad,
        "text": conv("".join(s.text for s in segs).strip()),
        "segments": [
            {"start": round(s.start, 2), "end": round(s.end, 2),
             "text": conv(s.text.strip()),
             "no_speech_prob": round(s.no_speech_prob, 3)}
            for s in segs
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="语音转文字（faster-whisper）")
    ap.add_argument("media")
    ap.add_argument("--model", default="medium", help="tiny/base/small/medium/large-v3")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--compute-type", default=None, help="默认 cpu=int8, cuda=float16")
    ap.add_argument("--lang", default="zh", help="语言代码，auto 表示自动")
    ap.add_argument("--no-vad", action="store_true", help="关闭 VAD（仅对照实验用）")
    ap.add_argument("--simplify", action="store_true", help="把繁体输出转成简体")
    ap.add_argument("--prompt", help="领域提示词：古文原文、专业术语、人名表等")
    ap.add_argument("--prompt-file", help="从文件读提示词（朗读场景直接给原文）")
    ap.add_argument("--glossary", help="术语表文件：一行一个词，自动拼进提示词")
    ap.add_argument("--json", help="把完整结果写成 JSON")
    args = ap.parse_args()

    ct = args.compute_type or ("float16" if args.device == "cuda" else "int8")
    prompt = voicekit.build_prompt(args.prompt, args.prompt_file, args.glossary)
    res = transcribe(
        args.media,
        model_size=args.model,
        device=args.device,
        compute_type=ct,
        language=None if args.lang == "auto" else args.lang,
        vad=not args.no_vad,
        simplify=args.simplify,
        initial_prompt=prompt,
    )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
