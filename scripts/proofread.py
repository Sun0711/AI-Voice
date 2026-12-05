# -*- coding: utf-8 -*-
"""proofread.py — 朗读校对：一份原文 + 一段录音 → 逐句告诉你哪几句对不上。

用法：
    python scripts/proofread.py 录音.wav --text 原文.txt
    python scripts/proofread.py 录音.wav --text 原文.txt --model small
    python scripts/proofread.py 录音.wav --text 原文.txt --cross-check   # 要确认「真的全对」时用

为什么默认只跑一遍、又为什么「全绿」要再跑一遍：
    把原文整段当提示词喂进去，识别准确率会从 ~0.81 抬到 1.00。代价是
    **它会把读错的字按原文补回去**。实测：原文写「心季」、音频念的是「心悸」
    带提示的那遍输出「心季」，判定「一致」——最该抓的问题恰好被漏掉了。
    （docs/03-踩坑记录.md 第 7 节）

    所以默认只跑带提示的一遍（快、少误报）；而当它报「全部一致」时，
    正是最该用第二遍交叉核对的时刻 —— 加 --cross-check，再跑一遍不带提示的。
    两遍合并后的判定：
        一致   A、B 都跟原文对得上
        不符   A 就跟原文对不上（差异以 A 为准，A 更准）
        存疑   A 对上了、B 对不上 → 可能读错被补对了，也可能只是模型没听准，**回听这一句**

⚠️ 「对不上」≠「你读错了」。这个工具负责定位，不负责定罪。
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voicekit  # noqa: E402
from transcribe import _register_cuda_dlls, to_simplified, transcribe  # noqa: E402

SENT_END = "。！？!?；;…\n"

IGNORE = set("，,。.、；;：:！!？?…—－-~～《》〈〉“”\"'‘’（）()【】[]{}·　 \t\r\n")


def split_sentences(text: str) -> list[str]:
    """按中文断句符号切成句子，保留顺序。"""
    out: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch in SENT_END:
            s = "".join(cur).strip()
            if s:
                out.append(s)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def clean(text: str) -> str:
    """去掉标点空白，繁转简 —— 只留下要比对的字。"""
    return "".join(ch for ch in to_simplified(text) if ch not in IGNORE)


def align(ref: str, hyp: str):
    """字级对齐。返回 (opcodes, ref2hyp)，ref2hyp[i] 是原文第 i 字在结果里的下标。"""
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    ref2hyp = [-1] * len(ref)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace"):
            for k in range(min(i2 - i1, j2 - j1)):
                ref2hyp[i1 + k] = j1 + k
    return sm.get_opcodes(), ref2hyp


def sentence_text(opcodes, a: int, b: int, hyp: str) -> str:
    """把这句话实际听到的字拼回来。

    对齐出来的 opcode 可能横跨好几句（整段都对时就是一个大 equal），
    所以要按句子区间把 hyp 的切片也掐出来，不能整段 append。
    """
    parts = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "insert":
            if a <= i1 < b:
                parts.append(hyp[j1:j2])
            continue
        if i2 <= a or i1 >= b:
            continue
        lo, hi = max(i1, a), min(i2, b)
        parts.append(hyp[j1 + (lo - i1): j1 + (hi - i1)])
    return "".join(parts)


def sentence_fragments(opcodes, a: int, b: int, ref: str, hyp: str):
    """把落在原文区间 [a,b) 里的差异片段抽出来。"""
    frags = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if tag == "insert":
            if a <= i1 < b:
                frags.append(("insert", "", hyp[j1:j2]))
            continue
        if i2 <= a or i1 >= b:
            continue
        lo, hi = max(i1, a), min(i2, b)
        frags.append((tag, ref[lo:hi], hyp[j1 + (lo - i1): j1 + (hi - i1)]))
    return frags


def judge(ratio: float, n_frags: int) -> str:
    if n_frags == 0:
        return "一致"
    if ratio >= 0.6:
        return "个别字不符"
    if ratio > 0:
        return "多处不符"
    return "整句没对上"


def fmt_frags(frags) -> str:
    parts = []
    for tag, r, h in frags:
        if tag == "insert":
            parts.append(f"多「{h}」")
        elif not h:
            parts.append(f"漏「{r}」")
        else:
            parts.append(f"{r} → {h}")
    return "；".join(parts) or "—"


def esc(s: str) -> str:
    """表格里不能出现竖线。"""
    return s.replace("|", "｜")


def analyze(ref_raw: str, hyp_raw: str) -> dict:
    """跑一遍对齐，返回逐句结果和总体命中。"""
    sents = split_sentences(ref_raw)
    cleans = [clean(s) for s in sents]
    ref = "".join(cleans)
    hyp = clean(hyp_raw)

    spans = []
    off = 0
    for c in cleans:
        spans.append((off, off + len(c)))
        off += len(c)

    opcodes, ref2hyp = align(ref, hyp)

    rows = []
    matched_total = 0
    for idx, (a, b) in enumerate(spans):
        if b == a:
            continue
        matched = sum(1 for k in range(a, b)
                      if ref2hyp[k] >= 0 and ref[k] == hyp[ref2hyp[k]])
        matched_total += matched
        ratio = matched / (b - a)
        frags = sentence_fragments(opcodes, a, b, ref, hyp)
        rows.append({
            "no": idx + 1,
            "ref": sents[idx],
            "heard": sentence_text(opcodes, a, b, hyp),
            "ratio": round(ratio, 4),
            "verdict": judge(ratio, len(frags)),
            "frags": fmt_frags(frags),
            "n_frags": len(frags),
        })

    extra = [hyp[j1:j2] for tag, i1, _i2, j1, j2 in opcodes
             if tag == "insert" and not any(a <= i1 < b for a, b in spans)]

    return {
        "rows": rows,
        "ref_chars": len(ref),
        "hyp_chars": len(hyp),
        "matched": matched_total,
        "acc": matched_total / len(ref) if ref else 0.0,
        "extra": "".join(extra),
    }


def build_report(audio: Path, text_path: Path, prompt_res: dict | None,
                 a: dict, b: dict | None) -> tuple[str, dict]:
    rows_b = {r["no"]: r for r in b["rows"]} if b else {}
    rows = []
    for r in a["rows"]:
        rb = rows_b.get(r["no"])
        if r["n_frags"]:
            verdict = "不符"
        elif rb is not None and rb["n_frags"]:
            verdict = "存疑"
        else:
            verdict = "一致"
        rows.append({**r, "final": verdict, "b_frags": rb["frags"] if rb else ""})

    n_exact = sum(1 for r in rows if r["final"] == "一致")
    n_bad = sum(1 for r in rows if r["final"] == "不符")
    n_doubt = sum(1 for r in rows if r["final"] == "存疑")

    summary = {
        "audio": str(audio),
        "text": str(text_path),
        "model": prompt_res["model"] if prompt_res else "-",
        "duration_s": prompt_res["duration_s"] if prompt_res else None,
        "acc_prompt": round(a["acc"], 4),
        "acc_free": round(b["acc"], 4) if b else None,
        "ref_chars": a["ref_chars"],
        "sentences": len(rows),
        "exact": n_exact,
        "mismatch": n_bad,
        "doubt": n_doubt,
        "rows": rows,
        "prompt_text": prompt_res["text"] if prompt_res else "",
        "free_text": None,
    }

    L = []
    L.append("# 朗读校对报告\n")

    if b is not None:
        L.append("> 跑了两遍：**A 遍带原文提示**（准，但可能把错处按原文补对）、"
                 "**B 遍不带提示**（笨，但只写听到的）。两遍对不上的句子标「存疑」。\n")

    L.append("| 项 | 值 |\n|---|---|")
    L.append(f"| 录音 | `{audio}` |")
    L.append(f"| 原文 | `{text_path}` |")
    if prompt_res:
        L.append(f"| 模型 | {prompt_res['model']} |")
        L.append(f"| 音频时长 | {prompt_res['duration_s']} s |")
    L.append(f"| 字数 / 句数 | {a['ref_chars']} / {len(rows)} |")
    L.append(f"| 准确率 A 遍（带提示） | **{a['acc']:.1%}**（{a['matched']}/{a['ref_chars']} 字） |")
    if b is not None:
        L.append(f"| 准确率 B 遍（无提示） | {b['acc']:.1%}（{b['matched']}/{b['ref_chars']} 字） |")
    L.append(f"| 句子 | 一致 {n_exact} · 不符 {n_bad} · 存疑 {n_doubt} |")

    if b is None and n_bad == 0:
        L.append("")
        L.append("> ⚠️ **全绿不等于读对了。** 这一遍带着原文提示词，它会把读错的字按原文补回去")
        L.append("> （实测：原文写「心季」、音频念的是「心悸」，判成了「一致」）。")
        L.append("> 要确认真的全对，加 `--cross-check` 再跑一遍不带提示的对照。")

    flagged = [r for r in rows if r["final"] != "一致"]
    if flagged:
        L.append("\n## 要看的句子\n")
        L.append("| # | 判定 | 原文 | 差异 |")
        L.append("|---|---|---|---|")
        for r in flagged:
            if r["final"] == "不符":
                L.append(f"| {r['no']} | 不符 | {esc(r['ref'])} | {esc(r['frags'])} |")
            else:
                L.append(f"| {r['no']} | 存疑 | {esc(r['ref'])} | 无提示时：{esc(r['b_frags'])} |")
    else:
        L.append("\n## 要看的句子\n\n没有。两遍都跟原文对得上。")

    if b is not None and b["extra"]:
        L.append(f"\n> B 遍还听出了原文没有的字：`{b['extra']}`")

    L.append("\n## 逐句对照\n")
    if b is not None:
        L.append("| # | 判定 | 原文 | A 遍听到 | B 遍听到 |")
        L.append("|---|---|---|---|---|")
        for r in rows:
            rb = rows_b.get(r["no"])
            L.append(f"| {r['no']} | {r['final']} | {esc(r['ref'])} | "
                     f"{esc(r['heard'])} | {esc(rb['heard']) if rb else ''} |")
    else:
        L.append("| # | 判定 | 原文 | 听到 |")
        L.append("|---|---|---|---|")
        for r in rows:
            L.append(f"| {r['no']} | {r['final']} | {esc(r['ref'])} | {esc(r['heard'])} |")

    if prompt_res:
        L.append("\n## A 遍（带提示）识别全文\n")
        L.append("```")
        L.append(prompt_res["text"])
        L.append("```")

    L.append("\n> 「对不上」不一定是读错了：也可能是模型听错，或者原文与朗读稿不是同一版。")
    L.append("> 标记了编号的句子，回听录音对应位置再判断。")

    return "\n".join(L) + "\n", summary


def main() -> int:
    ap = argparse.ArgumentParser(description="朗读校对：原文 + 录音 → 逐句差异")
    ap.add_argument("audio", help="录音文件（wav/mp3/mp4 都行）")
    ap.add_argument("--text", required=True, help="原文文件（UTF-8）")
    ap.add_argument("--model", default="medium", help="tiny/base/small/medium/large-v3")
    ap.add_argument("--device-kind", dest="device_kind", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--cross-check", dest="cross_check", action="store_true",
                    help="再跑一遍不带提示的做交叉核对：能抓出被提示词补对的错，"
                         "但慢一倍，且会多报「存疑」")
    ap.add_argument("--no-prompt", action="store_true", help="A 遍也不给提示（对照实验用）")
    ap.add_argument("--md", help="报告路径（默认 runtime/proofread_<音频名>.md）")
    ap.add_argument("--json", help="同时输出机器可读的 JSON")
    args = ap.parse_args()

    audio = Path(args.audio)
    text_path = Path(args.text)
    ref_raw = text_path.read_text(encoding="utf-8").strip()
    if not ref_raw:
        ap.error("原文是空的")

    ct = "float16" if args.device_kind == "cuda" else "int8"
    two_pass = args.cross_check

    # 模型只加载一次，两遍复用
    _register_cuda_dlls()
    from faster_whisper import WhisperModel
    model = WhisperModel(voicekit.resolve_model(args.model), device=args.device_kind,
                         compute_type=ct, download_root=str(voicekit.MODEL_ROOT))

    def run(initial_prompt):
        return transcribe(str(audio), model_size=args.model, device=args.device_kind,
                          compute_type=ct, language="zh", vad=True, simplify=False,
                          initial_prompt=initial_prompt, _loaded_model=model)

    prompt_res = run(None if args.no_prompt else ref_raw)
    a = analyze(ref_raw, prompt_res["text"])
    b = None
    free_res = None
    if two_pass:
        free_res = run(None)
        b = analyze(ref_raw, free_res["text"])

    report, summary = build_report(audio, text_path, prompt_res, a, b)
    if free_res is not None:
        summary["free_text"] = free_res["text"]

    md_path = Path(args.md) if args.md else voicekit.RUNTIME / f"proofread_{audio.stem}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(report, encoding="utf-8")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

    print(f"sentences={summary['sentences']} exact={summary['exact']} "
          f"mismatch={summary['mismatch']} doubt={summary['doubt']} "
          f"acc_prompt={summary['acc_prompt']:.3f}"
          + (f" acc_free={summary['acc_free']:.3f}" if summary["acc_free"] is not None else ""))
    print(f"report -> {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
