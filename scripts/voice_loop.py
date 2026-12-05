# -*- coding: utf-8 -*-
"""voice_loop.py — 让这台机器「一直听着」。

工作方式（半双工接力）：
    麦克风常开 → 能量检测判断一句说完了 → 切出这段音频
    → faster-whisper 转文字 → 打印 / 写 jsonl →（可选）用台湾女声复述回去

为什么不做「真·实时全双工」：
    这个智能体（DSH）本身是回合制的，我的思考发生在你发消息之后。
    所以「听」由这个常驻进程负责，「想」还是由我来做——
    它把你说的话落成文字，我在下一轮直接读。

用法：
    python scripts/voice_loop.py listen --seconds 60
    python scripts/voice_loop.py listen --seconds 60 --echo
    python scripts/voice_loop.py listen --model small --device 2
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voicekit  # noqa: E402

SR = 16000
FRAME_MS = 30
FRAME = int(SR * FRAME_MS / 1000)          # 480 samples
CALIBRATE_S = 0.7


def db(x: float) -> float:
    return 20.0 * np.log10(max(x, 1e-9))


def load_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel
    models_dir = voicekit.ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return WhisperModel(voicekit.resolve_model(model_size), device=device,
                        compute_type=compute_type, download_root=str(models_dir))


def listen(args) -> int:
    import sounddevice as sd

    dev = voicekit.pick_input(args.device)
    info = sd.query_devices(dev)
    print(f"[设备] [{dev}] {info['name']}", flush=True)

    model = load_model(args.model, args.device_kind, args.compute_type)
    print(f"[模型] {args.model}/{args.device_kind}/{args.compute_type} 就绪", flush=True)

    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    out_dir = voicekit.RUNTIME / "heard"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = voicekit.RUNTIME / "heard.jsonl"

    # ---- 噪声底：静默采样 0.7 秒 ----
    print("[校准] 请安静 0.7 秒 ...", flush=True)
    stream = sd.InputStream(device=dev, channels=1, samplerate=SR, blocksize=FRAME,
                            dtype="float32", callback=cb)
    stream.start()
    calib = []
    t_end = time.time() + CALIBRATE_S
    while time.time() < t_end:
        try:
            calib.append(float(np.sqrt(np.mean(q.get(timeout=0.5) ** 2))))
        except queue.Empty:
            pass
    noise_db = db(float(np.median(calib))) if calib else -60.0
    thr_db = max(noise_db + 12.0, -50.0)
    print(f"[校准] 环境 {noise_db:.1f} dBFS，人声门限 {thr_db:.1f} dBFS", flush=True)

    started = time.time()
    deadline = started + args.seconds if args.seconds else None
    buf: list[np.ndarray] = []
    preroll: list[np.ndarray] = []
    speech_run = 0
    silence_run = 0
    recording = False
    utt_no = 0
    results = []

    print(f"[聆听] 开始（上限 {args.seconds or '∞'} 秒，Ctrl+C 结束）……", flush=True)

    def flush_utterance() -> None:
        nonlocal utt_no, buf, recording, silence_run, speech_run
        if not buf:
            return
        audio = np.concatenate(buf)
        dur = len(audio) / SR
        buf = []
        recording = False
        silence_run = 0
        speech_run = 0
        if dur < 0.35:
            return
        utt_no += 1
        wav = out_dir / f"utt_{datetime.now():%H%M%S}_{utt_no:02d}.wav"
        voicekit.write_wav(wav, audio, SR)
        t0 = time.time()
        segs, _info = model.transcribe(
            str(wav), language="zh", beam_size=5, vad_filter=True,
            # 必须为 True：VAD 会把一句长话切成多块，逐块独立解码时，
            # 后面的块会偏离前面已建立的语言风格。实测同一段《长恨歌》录音：
            # False -> 相似度 0.836（后半段崩成"誓然扶起家务力"），
            # True  -> 相似度 1.000（56 字一字不差）。
            condition_on_previous_text=True,
            initial_prompt=args.prompt,
            vad_parameters={"min_silence_duration_ms": 400},
        )
        seg_list = list(segs)
        text = "".join(s.text for s in seg_list).strip()
        ms = int((time.time() - t0) * 1000)
        rel = time.time() - started
        stamp = f"{int(rel // 60):02d}:{rel % 60:05.2f}"
        if not text:
            print(f"  [{stamp}] （{dur:.1f}s，没听出字，跳过）", flush=True)
            wav.unlink(missing_ok=True)
            return
        print(f"  [{stamp}] {text}   ({dur:.1f}s 音频 / {ms}ms 识别)", flush=True)
        rec = {"t": round(rel, 2), "audio": str(wav), "dur": round(dur, 2),
               "text": text, "asr_ms": ms,
               "no_speech": round(max((s.no_speech_prob for s in seg_list), default=0), 3)}
        results.append(rec)
        with jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if args.echo:
            voicekit.say(text)
            # 说完把自己刚才的声音丢掉，别让它听见自己
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            time.sleep(0.25)

    try:
        while True:
            now = time.time()
            if deadline and now >= deadline:
                break
            try:
                block = q.get(timeout=0.2)
            except queue.Empty:
                continue
            rms = float(np.sqrt(np.mean(block ** 2)))
            level = db(rms)
            voiced = level > thr_db

            if not recording:
                preroll.append(block)
                if len(preroll) > 10:          # 保留最近 300ms 作为句首，避免咬掉头字
                    preroll.pop(0)
                speech_run = speech_run + 1 if voiced else 0
                if speech_run >= 3:
                    recording = True
                    buf = preroll[:]           # 带上句首
                    preroll = []
                    silence_run = 0
            else:
                buf.append(block)
                silence_run = silence_run + 1 if not voiced else 0
                too_long = sum(len(b) for b in buf) / SR > args.max_utterance
                if silence_run >= 25 or too_long:   # 750ms 静音或超过 20 秒收尾
                    flush_utterance()
    except KeyboardInterrupt:
        print("\n[中断]", flush=True)
    finally:
        if recording:
            flush_utterance()
        stream.stop()
        stream.close()

    elapsed = time.time() - started
    print(f"\n[结束] 共 {len(results)} 句 / {elapsed:.1f} 秒，记录在 {jsonl}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="常驻聆听 + 转写")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("listen", help="持续听，把每句话转成文字")
    p.add_argument("--seconds", type=float, default=60, help="最长听多久（0 表示不限）")
    p.add_argument("--model", default="small",
                   help="tiny/base/small/medium/large-v3（实时场景建议 small，快 3 倍）")
    p.add_argument("--device-kind", dest="device_kind", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--compute-type", dest="compute_type", default="int8")
    p.add_argument("--device", type=int, help="麦克风设备号（默认自动挑阵列麦）")
    p.add_argument("--prompt", help="领域提示词：古文原文、专业术语、人名表等（显著提升准确率）")
    p.add_argument("--prompt-file", help="从文件读提示词：朗读时直接给原文，比一句话提示更准")
    p.add_argument("--glossary", help="术语表文件：一行一个词，自动拼进提示词")
    p.add_argument("--max-utterance", dest="max_utterance", type=float, default=30.0,
                   help="单句最长秒数，超过就强制切断（默认 30）")
    p.add_argument("--echo", action="store_true", help="把听到的话用女声复述一遍")

    sub.add_parser("devices", help="列出输入设备")
    args = ap.parse_args()

    if args.cmd == "devices":
        for i, name, ch in voicekit.list_inputs():
            mark = " <-- 默认" if i == voicekit.pick_input() else ""
            print(f"[{i}] {name} ({ch}ch){mark}")
        return 0

    args.prompt = voicekit.build_prompt(
        getattr(args, "prompt", None),
        getattr(args, "prompt_file", None),
        getattr(args, "glossary", None),
    )
    if args.prompt:
        print(f"[提示词] {len(args.prompt)} 字", flush=True)
    return listen(args)


if __name__ == "__main__":
    sys.exit(main())
