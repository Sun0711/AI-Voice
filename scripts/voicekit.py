# -*- coding: utf-8 -*-
"""voicekit.py — 语音能力公共底座。

三件事：
    pick_input()   挑一个「真的能收到声音」的麦克风
    synth()        文字 -> 台湾女声 mp3（Microsoft Edge 神经语音）
    play()         把音频从扬声器放出来

单独拆出来的原因：这台机器上系统默认麦克风是哑的（-91 dB），
不主动挑设备就会录到一片死寂，还以为是代码写错。
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
RUNTIME = ROOT / "runtime"


class TTSError(RuntimeError):
    """云端语音不可用（网络问题），调用方可用 sapi_synth 兜底。"""

DEFAULT_VOICE = "zh-TW-HsiaoChenNeural"   # 晓臻，台湾女声

VOICES = {
    "xiaozhen": "zh-TW-HsiaoChenNeural",
    "xiaoyu": "zh-TW-HsiaoYuNeural",
    "xiaoxiao": "zh-CN-XiaoxiaoNeural",
}

# 模型统一放在 D 盘，不写 C 盘用户目录
MODEL_ROOT = ROOT / "models"


def resolve_model(name: str) -> str:
    """把 small/medium 解析成 D 盘上的本地目录；没有就原样返回让库自己下。"""
    p = MODEL_ROOT / name
    if (p / "model.bin").exists():
        return str(p)
    return name


# ---------------- 提示词 / 术语表 ----------------
# 识别模型不知道你这份稿子里有哪个专业词。把词表当成「上文」喂给它，
# 解码时它就优先往这些字上靠。实测同一段录音：不给 4/11，给了 9/11
# （见 docs/03-踩坑记录.md 第 7 节）。

def read_glossary(path: str | Path) -> list[str]:
    """读术语表：一行一个，# 开头是注释，空行忽略。"""
    terms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms


def build_prompt(prompt: str | None = None,
                 prompt_file: str | Path | None = None,
                 glossary: str | Path | None = None,
                 max_chars: int = 800) -> str | None:
    """把几路「要说给模型听的话」拼成一条 initial_prompt。

    prompt      直接给的一句话
    prompt_file 原文文件（朗读场景：把整篇稿子喂进去，收益最大）
    glossary    术语表文件，自动拼成「可能出现的专业术语：A、B、C」
    """
    parts: list[str] = []
    if prompt:
        parts.append(prompt.strip())
    if prompt_file:
        parts.append(Path(prompt_file).read_text(encoding="utf-8").strip())
    if glossary:
        terms = read_glossary(glossary)
        if terms:
            parts.append("可能出现的专业术语：" + "、".join(terms))
    text = "。".join(p for p in parts if p)
    # initial_prompt 会被塞进解码上下文，太长了靠后的部分反而被挤掉
    return text[:max_chars] if text else None


# 优先选“阵列”麦克风：实测它才是通的，普通“麦克风”那路电平为 -91 dB
_PREFERRED_INPUT_HINTS = ("麦克风阵列", "Microphone Array", "Mic Array")

# 输出端：系统默认常常是「耳机」这个虚拟端点，笔记本喇叭根本没响。
# 优先挑真正带喇叭的端点；都没有才退回默认。
_PREFERRED_OUTPUT_HINTS = ("扬声器", "Speakers", "Speaker")
_OUTPUT_AVOID = ("耳机", "Headphone", "Hands-Free", "Nahimic", "Virtual", "混音")


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("找不到 ffmpeg，请确认它在 PATH 里")
    return exe


def list_inputs() -> list[tuple[int, str, int]]:
    """返回 [(设备号, 名字, 输入通道数)]"""
    import sounddevice as sd
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, d["name"], d["max_input_channels"]))
    return out


def pick_input(explicit: int | None = None) -> int:
    """选一个能用的输入设备。explicit 优先；否则按名字找阵列麦。"""
    import sounddevice as sd

    if explicit is not None:
        return explicit

    devices = sd.query_devices()
    for hint in _PREFERRED_INPUT_HINTS:
        for i, d in enumerate(devices):
            if d["max_input_channels"] > 0 and hint in d["name"]:
                return i
    default = sd.default.device[0]
    if default is not None and default >= 0:
        return int(default)
    raise RuntimeError("没有可用的麦克风")


async def _synth_async(text: str, voice: str, out: Path, rate: str, volume: str,
                       pitch: str = "+0Hz") -> Path:
    import edge_tts
    out.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate,
                                       volume=volume, pitch=pitch)
    await communicate.save(str(out))
    return out


def synth(text: str, out: Path | str, voice: str = DEFAULT_VOICE,
          rate: str = "+0%", volume: str = "+0%", pitch: str = "+0Hz",
          retries: int = 3) -> Path:
    """文字转语音，落盘 mp3。云端抖动时自动重试。

    pitch 用 Edge 原生变调（如 "+60Hz"），比 ffmpeg 后处理自然得多。
    """
    out = Path(out)
    last: Exception | None = None
    for i in range(retries):
        try:
            return asyncio.run(_synth_async(text, VOICES.get(voice, voice), out,
                                            rate, volume, pitch))
        except Exception as exc:  # noqa: BLE001
            last = exc
            if i + 1 < retries:
                time.sleep(1.5 * (i + 1))
    raise TTSError(f"云端语音不可用：{type(last).__name__}: {last}") from last


def sapi_synth(text: str, out_wav: Path | str) -> Path:
    """离线兜底：用 Windows 自带的 SAPI 发声（音色机械，但没网也能用）。"""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    txt = RUNTIME / "sapi_text.txt"
    txt.write_text(text, encoding="utf-8")
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$t = Get-Content -Raw -Encoding UTF8 -LiteralPath '{txt}';"
        f"$s.SetOutputToWaveFile('{out_wav}');"
        "$s.Speak($t);$s.SetOutputToNull();$s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True,
                   capture_output=True)
    return out_wav


def speak_text(text: str, out: Path | str | None = None,
               voice: str = DEFAULT_VOICE) -> tuple[Path, str]:
    """有网就云端台湾女声，没网就 SAPI 兜底。返回 (文件, 用了哪个引擎)。"""
    out = Path(out) if out else RUNTIME / "last_say.mp3"
    try:
        return synth(text, out, voice=voice), "edge-cloud"
    except TTSError:
        wav = out.with_suffix(".wav")
        return sapi_synth(text, wav), "windows-sapi"


def pick_output(explicit: int | None = None) -> int | None:
    """选一个会真正出声的输出设备。None 表示用系统默认。"""
    import sounddevice as sd

    if explicit is not None:
        return explicit

    devices = sd.query_devices()
    best = None
    for i, d in enumerate(devices):
        if d["max_output_channels"] < 1:
            continue
        name = d["name"]
        if any(bad in name for bad in _OUTPUT_AVOID):
            continue
        if any(hint in name for hint in _PREFERRED_OUTPUT_HINTS):
            # 优先 2 声道端点（多声道常是 HDMI/虚拟环绕）
            if best is None or d["max_output_channels"] < devices[best]["max_output_channels"]:
                best = i
    return best


def play(path: Path | str, device: int | None = None) -> None:
    """把音频放出来。默认挑「扬声器」端点，而不是系统默认的耳机端点。

    注意：这里不能用 sd.play()。sd.play() 内部会先 sd.stop()，
    把同一进程里正在录音的流一起停掉，录音缓冲区会留下 NaN。
    所以用独立的 OutputStream 播放。
    """
    import wave as _wave

    import numpy as np
    import sounddevice as sd

    path = Path(path)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    wav = RUNTIME / "playback_cache.wav"
    subprocess.run(
        [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-ar", "24000", "-ac", "1", "-y", str(wav)],
        check=True,
    )
    with _wave.open(str(wav)) as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype=np.int16)

    dev = device if device is not None else pick_output()
    try:
        with sd.OutputStream(samplerate=sr, channels=1, device=dev, dtype="int16") as stream:
            stream.write(data)
    except Exception:
        # 指定设备失败就退回系统默认（至少还能响）
        with sd.OutputStream(samplerate=sr, channels=1, dtype="int16") as stream:
            stream.write(data)


def say(text: str, voice: str = DEFAULT_VOICE) -> Path:
    """一句话：合成 + 外放，返回音频路径。"""
    RUNTIME.mkdir(parents=True, exist_ok=True)
    path, _engine = speak_text(text, RUNTIME / "last_say.mp3", voice=voice)
    play(path)
    return path


def duration(path: Path | str) -> float:
    """读音频时长（秒）。"""
    exe = shutil.which("ffprobe") or _ffmpeg().replace("ffmpeg", "ffprobe")
    r = subprocess.run(
        [exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def write_wav(path: Path | str, samples, samplerate: int) -> None:
    """把 float32 [-1,1] 数组写成 16-bit PCM wav。"""
    import numpy as np
    data = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (data * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    print("输入设备：")
    for i, name, ch in list_inputs():
        print(f"  [{i}] {name}  ({ch}ch)")
    print("默认选择：", pick_input())
