# -*- coding: utf-8 -*-
"""fetch_model.py — 把 faster-whisper 模型下到本地指定目录。

为什么要自己写：
    huggingface_hub 在这台机器上会卡在 0 字节（Xet 传输 + 网络），
    国内直连 huggingface.co 超时，走 hf-mirror 单连接又只有几十 KB/s。
    这里用「多连接分段 + 断点续传」，速度能到 2-3 MB/s。

用法：
    python scripts/fetch_model.py small
    python scripts/fetch_model.py medium --out D:\\AI-Voice\\models
    python scripts/fetch_model.py large-v3 --conns 6
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

MIRROR = "https://hf-mirror.com"
REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
}
SMALL_FILES = ["config.json", "tokenizer.json", "vocabulary.txt"]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def url(repo: str, name: str) -> str:
    return f"{MIRROR}/{repo}/resolve/main/{name}"


def fetch_small(repo: str, name: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(url(repo, name), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, dest.open("wb") as f:
        f.write(r.read())


def head_size(repo: str, name: str) -> int:
    req = urllib.request.Request(url(repo, name), headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def ranged(url_: str, start: int, end: int, dest: Path, buf: int = 1 << 20) -> int:
    """下载 [start, end] 区间并写入文件对应位置，返回字节数。

    必须校验 HTTP 206：服务器若忽略 Range 返回 200（整份文件），
    写到偏移位置就会把别的分段覆盖坏 —— 第一次下载就是这样把 1.4G 写废的。
    """
    req = urllib.request.Request(url_, headers={**UA, "Range": f"bytes={start}-{end}"})
    written = 0
    want = end - start + 1
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"服务器未按范围返回（HTTP {r.status}），已中止")
        with dest.open("r+b") as f:
            f.seek(start)
            while written < want:
                chunk = r.read(min(buf, want - written))
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
    return written


def expected_sha256(repo: str, name: str) -> str | None:
    """从 HuggingFace API 取 LFS 文件的 sha256。镜像不返回 etag 时用这个。"""
    import json
    api = f"{MIRROR}/api/models/{repo}?blobs=true"
    try:
        req = urllib.request.Request(api, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
        for s in data.get("siblings", []):
            if s.get("rfilename") == name:
                return (s.get("lfs") or {}).get("sha256")
    except Exception:
        return None
    return None


def sha256_of(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="多连接下载 whisper 模型")
    ap.add_argument("name", choices=list(REPOS))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "models"))
    ap.add_argument("--conns", type=int, default=4)
    args = ap.parse_args()

    repo = REPOS[args.name]
    dest_dir = Path(args.out) / args.name
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] 小文件 {SMALL_FILES}")
    for n in SMALL_FILES:
        fetch_small(repo, n, dest_dir / n)
    print("      ok")

    target = dest_dir / "model.bin"
    total = head_size(repo, "model.bin")
    exp = expected_sha256(repo, "model.bin")
    have = target.stat().st_size if target.exists() else 0
    if have == total:
        got = sha256_of(target)
        if exp and got != exp:
            print(f"      已有文件校验不通过，重下。{got[:12]} != {exp[:12]}")
            target.unlink()
            have = 0
        else:
            print(f"[2/2] model.bin 已完整且校验通过（{total / 1048576:.0f} MB）")
            return 0
    if have > total:
        target.unlink()
        have = 0
    print(f"[2/2] model.bin {total / 1048576:.0f} MB，已有 {have / 1048576:.1f} MB，{args.conns} 连接")

    with target.open("wb") as f:
        f.truncate(total)

    span = (total - have) // args.conns
    ranges = []
    for i in range(args.conns):
        s = have + i * span
        e = total - 1 if i == args.conns - 1 else s + span - 1
        ranges.append((s, e))

    done = [0] * args.conns
    errors: list[str] = []

    def worker(i: int, s: int, e: int) -> None:
        try:
            done[i] = ranged(url(repo, "model.bin"), s, e, target)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"conn{i}: {type(exc).__name__}: {exc}")

    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(i, s, e), daemon=True)
               for i, (s, e) in enumerate(ranges)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(2)
        got = have + sum(done)
        speed = (got - have) / max(time.time() - t0, 1e-6) / 1048576
        print(f"\r      {got / 1048576:.1f}/{total / 1048576:.0f} MB  {speed:.2f} MB/s",
              end="", flush=True)
    for t in threads:
        t.join()

    size = target.stat().st_size
    print(f"\n      完成 {size / 1048576:.0f} MB")
    if errors:
        for e in errors:
            print("  错误", e, file=sys.stderr)
        return 1
    if size != total:
        print(f"  文件不完整（{size} != {total}）", file=sys.stderr)
        return 1

    got = sha256_of(target)
    if exp and got != exp:
        print(f"  sha256 校验失败：{got} != {exp}", file=sys.stderr)
        target.unlink()
        return 1
    print(f"  sha256 校验通过：{got}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
