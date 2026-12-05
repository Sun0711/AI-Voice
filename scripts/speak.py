# -*- coding: utf-8 -*-
"""speak.py — 把文字变成声音（台湾女生音色）。

用法：
    python scripts/speak.py "要说的文字"
    python scripts/speak.py --file 稿子.txt --out samples/x.mp3
    python scripts/speak.py "文字" --play     # 生成后直接外放
    python scripts/speak.py --list            # 看有哪些音色

走 Microsoft Edge 的神经语音（云端、免账号），音质接近商用。
需要联网，但不能离线；离线时请用 Windows 自带的 SAPI 兜底。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voicekit  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="文字转语音（台湾女声）")
    ap.add_argument("text", nargs="?", help="要朗读的文字")
    ap.add_argument("--file", help="从文本文件读取（UTF-8）")
    ap.add_argument("--out", help="输出 mp3 路径")
    ap.add_argument("--voice", default="xiaozhen", choices=list(voicekit.VOICES), help="音色代号")
    ap.add_argument("--voice-id", help="直接指定完整音色名，如 zh-TW-HsiaoYuNeural")
    ap.add_argument("--rate", default="+0%", help="语速，如 -10%% 慢、+15%% 快")
    ap.add_argument("--volume", default="+0%")
    ap.add_argument("--play", action="store_true", help="生成后外放")
    ap.add_argument("--list", action="store_true", help="列出音色")
    args = ap.parse_args()

    if args.list:
        for k, v in voicekit.VOICES.items():
            print(f"{k:10s} {v}")
        return 0

    text = args.text
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8").strip()
    if not text:
        ap.error("需要 text 或 --file")

    voice = args.voice_id or voicekit.VOICES[args.voice]
    out = Path(args.out) if args.out else voicekit.SAMPLES / f"speak_{args.voice}.mp3"

    try:
        voicekit.synth(text, out, voice=voice, rate=args.rate, volume=args.volume)
        engine = "edge-cloud"
    except voicekit.TTSError:
        out = out.with_suffix(".wav")
        voicekit.sapi_synth(text, out)
        engine = "windows-sapi（离线兜底，音色较机械）"

    dur = voicekit.duration(out)
    print(f"OK  {out}  {out.stat().st_size / 1024:.1f} KB  {dur:.1f}s  {engine}  chars={len(text)}")
    if args.play:
        voicekit.play(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
