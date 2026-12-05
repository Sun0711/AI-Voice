# -*- coding: utf-8 -*-
"""selftest.py — 三条链路的自证（不需要人参与）。

三个检查：
    1. 说    文字 -> mp3，能不能生成、能不能解码
    2. 听    把刚才那段语音转回文字，与原文逐字比对，给出准确率
    3. 回路  从喇叭放出去、用麦克风录回来、再转文字
            —— 这一项同时验证「喇叭真的有声音」和「麦克风真的在收」

第 3 项最关键：它绕开了「我以为它在放」的自欺。
如果系统静音、喇叭没接、麦克风选错，这一项会直接失败。

用法：
    python scripts/selftest.py
    python scripts/selftest.py --model small --skip-loopback
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voicekit  # noqa: E402
from transcribe import transcribe  # noqa: E402

TRUTH = "你好，我是你的语音助手，现在做一次自我检测，请听到这句话之后继续。"
SR = 16000


def norm(s: str) -> str:
    for ch in "，。、！？,.!? ":
        s = s.replace(ch, "")
    return s


def to_cn(s: str) -> str:
    """只用于算准确率：把繁简统一，否则同样内容会因为字形不同被扣分。
    转写输出本身不改（用户要求保持原样）。"""
    try:
        from zhconv import convert
        return convert(s, "zh-cn")
    except Exception:
        return s


def acc(truth: str, hyp: str) -> float:
    return round(difflib.SequenceMatcher(None, norm(to_cn(truth)), norm(to_cn(hyp))).ratio(), 3)


def check_tts(voice: str) -> dict:
    out = voicekit.SAMPLES / "自检_合成.mp3"
    t0 = time.time()
    path, engine = voicekit.speak_text(TRUTH, out, voice=voice)
    ms = int((time.time() - t0) * 1000)
    dur = voicekit.duration(path)
    return {"ok": path.exists() and dur > 0.5, "file": str(path), "engine": engine,
            "duration_s": round(dur, 2), "kb": round(path.stat().st_size / 1024, 1),
            "synth_ms": ms, "chars_per_s": round(len(TRUTH) / dur, 2) if dur else 0}


def check_asr(model: str, device: str, src: str) -> dict:
    r = transcribe(src, model_size=model, device=device,
                   compute_type="float16" if device == "cuda" else "int8", language="zh")
    return {"ok": bool(r["text"]), "hyp": r["text"], "truth": TRUTH,
            "acc": acc(TRUTH, r["text"]), "asr_s": r["asr_s"], "rtf": r["rtf"],
            "model": r["model"]}


def check_loopback(model: str, device: str, src: str) -> dict:
    import sounddevice as sd

    dur = voicekit.duration(src)
    dev = voicekit.pick_input()
    dev_name = sd.query_devices(dev)["name"]

    # 用回调采集，不要用 sd.rec + sd.wait：
    # sd.wait() 等的是「最后一个流」，两个流并存时行为不可靠，
    # 而且 sd.play 会 stop 掉录音流，导致缓冲区留下 NaN。
    captured: list[np.ndarray] = []

    def cb(indata, frames, t, status):
        captured.append(indata.copy())

    stream = sd.InputStream(device=dev, channels=1, samplerate=SR,
                            dtype="float32", callback=cb)
    stream.start()
    time.sleep(0.5)
    voicekit.play(src)          # 阻塞到放完
    time.sleep(0.5)
    stream.stop()
    stream.close()

    audio = np.concatenate(captured)[:, 0] if captured else np.zeros(1, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-9))
    wav = voicekit.RUNTIME / "循环录音.wav"
    voicekit.RUNTIME.mkdir(parents=True, exist_ok=True)
    voicekit.write_wav(wav, audio, SR)

    r = transcribe(str(wav), model_size=model, device=device,
                   compute_type="float16" if device == "cuda" else "int8", language="zh")
    return {"ok": acc(TRUTH, r["text"]) > 0.5, "device": f"[{dev}] {dev_name}",
            "rec_seconds": round(len(audio) / SR, 2),
            "rec_peak": round(peak, 4), "rec_rms_dbfs": round(rms_db, 1),
            "hyp": r["text"], "acc": acc(TRUTH, r["text"]), "wav": str(wav)}


def main() -> int:
    ap = argparse.ArgumentParser(description="语音链路自检")
    ap.add_argument("--model", default="small")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--voice", default="xiaozhen")
    ap.add_argument("--skip-loopback", action="store_true")
    args = ap.parse_args()

    report = {"truth": TRUTH, "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("[1/3] 说话 ...", flush=True)
    report["tts"] = check_tts(args.voice)
    print(f"      {report['tts']}")

    print("[2/3] 听写 ...", flush=True)
    report["asr"] = check_asr(args.model, args.device, report["tts"]["file"])
    print(f"      acc={report['asr']['acc']}  {report['asr']['hyp']}")

    if not args.skip_loopback:
        print("[3/3] 喇叭→空气→麦克风 回路 ...（会有声音，约 20 秒）", flush=True)
        report["loopback"] = check_loopback(args.model, args.device, report["tts"]["file"])
        print(f"      {report['loopback']}")

    out = voicekit.RUNTIME / "selftest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = all(v.get("ok") for k, v in report.items() if isinstance(v, dict))
    print(f"\n{'全部通过' if passed else '有项目未通过'}  -> {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
