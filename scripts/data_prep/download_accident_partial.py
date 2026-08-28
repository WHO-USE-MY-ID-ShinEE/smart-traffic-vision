"""只下载 ACCIDENT 数据集的 real 部分（真实 CCTV 事故视频 + 标注），跳过 17GB 全量包。

原理：调用 Kaggle API 列出数据集文件 -> 只挑选 real_videos/*、metadata-real.csv、
annotation_classes.yaml -> 逐个下载到目标目录（保持原有目录结构）。

用法（cmd）：
  1) 先配置凭据（任选其一）：
     a) 新建 C:\\Users\\你的用户名\\.kaggle\\kaggle.json，内容：
        {"username":"你的Kaggle用户名","key":"你的token"}
     b) 或设置环境变量 KAGGLE_USERNAME / KAGGLE_KEY

  2) 先 dry-run 看会下载哪些文件、多大：
     conda activate ks
     python scripts/data_prep/download_accident_partial.py --dry-run

  3) 正式下载：
     python scripts/data_prep/download_accident_partial.py --out D:/data/accident/accidentbench
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

OWNER = "picekl"
SLUG = "accident"
API = "https://www.kaggle.com/api/v1"


def load_creds() -> tuple[str, str] | tuple[None, None]:
    env_user = os.environ.get("KAGGLE_USERNAME")
    env_key = os.environ.get("KAGGLE_KEY")
    if env_user and env_key:
        return env_user, env_key
    for p in (Path.home() / ".kaggle" / "kaggle.json", Path("kaggle.json")):
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                return d.get("username"), d.get("key")
            except Exception:
                continue
    return None, None


def _auth_header(username: str, key: str) -> dict:
    if username and key:
        token = base64.b64encode(f"{username}:{key}".encode("utf-8")).decode("ascii")
        return {"Authorization": f"Basic {token}"}
    return {}


def api_json(path: str, username: str, key: str) -> dict:
    req = Request(API + path, headers=_auth_header(username, key))
    with urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def api_download(path: str, username: str, key: str, out: Path) -> None:
    req = Request(API + path, headers=_auth_header(username, key))
    with urlopen(req, timeout=120) as r:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/data/accident/accidentbench", help="输出目录")
    ap.add_argument("--dry-run", action="store_true", help="只列出将下载的文件，不真正下载")
    ap.add_argument("--include-synthetic", action="store_true", help="同时下载 synthetic 部分（默认不下载）")
    ap.add_argument("--max-files", type=int, default=None, help="最多下载文件数（调试用）")
    args = ap.parse_args()

    username, key = load_creds()
    if not (username and key):
        print("[错误] 未找到 Kaggle 凭据。请先创建 ~/.kaggle/kaggle.json 或设置 KAGGLE_USERNAME/KAGGLE_KEY。")
        sys.exit(1)

    print(f"正在读取数据集文件清单: {OWNER}/{SLUG} ...")
    view = api_json(f"/datasets/view/{OWNER}/{SLUG}", username, key)
    resources = view.get("resources") or []
    if not resources:
        print("[提示] view 接口未返回 resources，尝试用 metadata 接口...")
        meta = api_json(f"/datasets/metadata/{OWNER}/{SLUG}", username, key)
        resources = meta.get("resources") or []
    if not resources:
        print("[错误] 无法获取文件清单（可能网络被墙，需挂代理）。")
        sys.exit(1)

    # 挑选文件
    picked = []
    for r in resources:
        name = r.get("name", "")
        if not args.include_synthetic and (
            name.startswith("synthetic") or "synthetic" in name.lower()
        ):
            continue
        if name.startswith("real_videos/") or name in (
            "real_videos.zip", "metadata-real.csv", "annotation_classes.yaml",
        ):
            picked.append(r)
    picked.sort(key=lambda r: r.get("name", ""))

    total = sum(int(r.get("totalBytes", 0)) for r in picked)
    print(f"\n将下载 {len(picked)} 个文件，合计 {total/1024**3:.2f} GB：\n")
    for r in picked:
        print(f"  {r.get('name')}  ({int(r.get('totalBytes', 0))/1024**2:.1f} MB)")

    if args.dry_run:
        print("\n[dry-run] 未下载任何文件。确认无误后去掉 --dry-run 再跑。")
        return

    out_root = Path(args.out)
    done = 0
    for r in picked:
        name = r.get("name", "")
        # 下载接口路径：/datasets/download/{owner}/{slug}/{相对路径}
        rel = name
        out = out_root / rel
        if out.exists() and out.stat().st_size == int(r.get("totalBytes", 0)):
            print(f"[跳过] 已存在 {name}")
            done += 1
            continue
        url_path = f"/datasets/download/{OWNER}/{SLUG}/" + "/".join(quote(seg) for seg in rel.split("/"))
        try:
            api_download(url_path, username, key, out)
            done += 1
            print(f"[ok] {name}")
        except Exception as e:
            print(f"[失败] {name}: {e}")
        time.sleep(0.2)

    print(f"\n完成：成功 {done}/{len(picked)} 个文件，输出到 {out_root}")


if __name__ == "__main__":
    main()
