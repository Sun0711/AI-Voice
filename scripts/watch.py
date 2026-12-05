# -*- coding: utf-8 -*-
"""watch.py — 看视频：把一段视频变成「我能读的东西」。

自包含实现，只依赖 ffmpeg + faster-whisper，不依赖任何外部技能仓库。

产出四样东西（都在 --out 目录里）：
    meta.json       时长、分辨率、码率、有几个音轨
    sheet.png       N 帧拼图：一张图先看全片结构
    frames/         关键帧原图（要读小字时看这些）
    timeline.json   切点（镜头变化）时间、静音段、逐段转写
    report.md       人话版观看报告

用法：
    python scripts/watch.py 视频.mp4
    python scripts/watch.py 视频.mp4 --frames 25 --model medium --no-audio
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voicekit  # noqa: E402
from transcribe import transcribe  # noqa: E402


def ffmpeg_bin() -> str:
    import shutil
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("找不到 ffmpeg")
    return exe


def ffprobe_bin() -> str:
    import shutil
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("找不到 ffprobe")
    return exe


def probe(media: Path) -> dict:
    r = subprocess.run(
        [ffprobe_bin(), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(media)],
        capture_output=True, text=True, check=True,
    )
    raw = json.loads(r.stdout)
    fmt = raw.get("format", {})
    v = next((s for s in raw["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in raw["streams"] if s["codec_type"] == "audio"), None)

    def fps(s):
        if not s or "r_frame_rate" not in s:
            return None
        num, den = s["r_frame_rate"].split("/")
        return round(int(num) / int(den), 3) if int(den) else None

    return {
        "file": media.name,
        "duration_s": round(float(fmt.get("duration", 0)), 3),
        "size_mb": round(int(fmt.get("size", 0)) / 1048576, 2),
        "width": v and v.get("width"),
        "height": v and v.get("height"),
        "fps": fps(v),
        "frames": v and v.get("nb_frames"),
        "vcodec": v and v.get("codec_name"),
        "acodec": a and a.get("codec_name"),
        "has_audio": a is not None,
    }


def detect_cuts(media: Path, threshold: float = 0.30) -> list[float]:
    """镜头切换点（画面突变）。零 token 成本，全片逐帧算。"""
    r = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-i", str(media), "-an",
         "-filter:v", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    times = []
    for line in r.stderr.splitlines():
        m = re.search(r"pts_time:\s*([0-9.]+)", line)
        if m:
            times.append(round(float(m.group(1)), 3))
    # 去重（同一时刻可能被多次记录）
    out = []
    for t in times:
        if not out or t - out[-1] > 0.15:
            out.append(t)
    return out


def contact_sheet(media: Path, out: Path, duration: float, n: int, cols: int) -> dict:
    """N 帧均匀拼图。第 k 格对应 t = k * duration / n。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = n / duration if duration else 1
    rows = (n + cols - 1) // cols
    vf = f"fps={fps:.6f},scale=320:-1,tile={cols}x{rows}"
    subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(media),
         "-vf", vf, "-frames:v", "1", "-y", str(out)],
        check=True,
    )
    mapping = [{"cell": k + 1, "row": k // cols + 1, "col": k % cols + 1,
                "t": round(k * duration / n, 2)} for k in range(n)]
    return {"sheet": str(out), "cols": cols, "rows": rows, "frames": n, "mapping": mapping}


def keyframes(media: Path, out_dir: Path, duration: float, n: int) -> list[str]:
    """按时间点抽关键帧原图（读小字用）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(n):
        t = k * duration / n
        p = out_dir / f"frame_{k + 1:02d}_{t:06.2f}s.png"
        subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}",
             "-i", str(media), "-frames:v", "1", "-y", str(p)],
            check=True,
        )
        if p.exists():
            paths.append(str(p))
    return paths


def extract_audio(media: Path, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(media),
         "-vn", "-ac", "1", "-ar", "16000", "-y", str(out)],
        check=True,
    )
    return out


def silence_spans(media: Path, noise_db: float = -35, min_dur: float = 0.6) -> list[dict]:
    r = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-i", str(media), "-vn",
         "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    spans, start = [], None
    for line in r.stderr.splitlines():
        m = re.search(r"silence_start:\s*(-?[0-9.]+)", line)
        if m:
            start = float(m.group(1))
        m = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m and start is not None:
            spans.append({"start": round(start, 2), "end": round(float(m.group(1)), 2)})
            start = None
    return spans


def build_report(meta: dict, cuts: list[float], silences: list[dict],
                 tr: dict | None, sheet: dict) -> str:
    lines = [f"# 观看报告：{meta['file']}", ""]
    cut_txt = ", ".join(f"{t}s" for t in cuts[:12])
    sil_txt = ", ".join(f"{s['start']}-{s['end']}s" for s in silences[:6])
    lines += [
        f"- 时长 {meta['duration_s']}s，{meta['width']}x{meta['height']}，{meta['fps']} fps，{meta['size_mb']} MB",
        f"- 音轨：{'有（' + str(meta['acodec']) + '）' if meta['has_audio'] else '无'}",
        f"- 镜头切换 {len(cuts)} 次" + (f"：{cut_txt}" if cuts else ""),
        f"- 静音段 {len(silences)} 个" + (f"：{sil_txt}" if silences else ""),
        f"- 拼图 {sheet['frames']} 帧（{sheet['cols']}列×{sheet['rows']}行）：{sheet['sheet']}",
    ]
    if tr:
        lines += ["", "## 说了什么", "",
                  f"模型 {tr['model']}，音频 {tr['duration_s']}s，耗时 {tr['asr_s']}s（RTF {tr['rtf']}）", ""]
        if not tr["text"]:
            lines.append("> 没有识别到语音。注意：检测到语音特征，但转写为空，可能音量太小。")
        for s in tr["segments"]:
            lines.append(f"- `{s['start']:>6.2f}s` {s['text']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="看视频：抽帧 + 切点 + 转写")
    ap.add_argument("media")
    ap.add_argument("--out", default="runtime/watch", help="输出目录")
    ap.add_argument("--frames", type=int, default=25, help="拼图帧数")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--keyframes", type=int, default=8, help="额外抽几张原图（0 表示不抽）")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--no-audio", action="store_true", help="跳过转写")
    args = ap.parse_args()

    media = Path(args.media).resolve()
    if not media.exists():
        print(f"找不到文件：{media}")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] 读元信息 {media.name}")
    meta = probe(media)
    print(f"      {meta['duration_s']}s {meta['width']}x{meta['height']} @{meta['fps']}fps")

    print("[2/5] 找镜头切点（逐帧扫描，不花 token）")
    cuts = detect_cuts(media)
    print(f"      切点 {len(cuts)} 个")

    print("[3/5] 拼一张总览图")
    sheet = contact_sheet(media, out / "sheet.png", meta["duration_s"], args.frames, args.cols)
    print(f"      {sheet['sheet']}")

    kf = []
    if args.keyframes:
        print(f"[4/5] 抽 {args.keyframes} 张原图")
        kf = keyframes(media, out / "frames", meta["duration_s"], args.keyframes)

    tr = None
    silences = []
    if meta["has_audio"] and not args.no_audio:
        print("[5/5] 听音轨")
        silences = silence_spans(media)
        wav = extract_audio(media, out / "audio.wav")
        tr = transcribe(str(wav), model_size=args.model, device=args.device, language="zh")
        print(f"      {tr['text'][:60] or '(无语音)'}")

    timeline = {"meta": meta, "cuts_s": cuts, "silences": silences,
                "sheet": sheet, "keyframes": kf, "transcript": tr}
    (out / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    report = build_report(meta, cuts, silences, tr, sheet)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"\n完成 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
