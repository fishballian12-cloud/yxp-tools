#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
edge_group.py — 图片「四周边缘分块相似」归类工具（单文件 CLI，无第三方服务依赖）

思路：把每张图的四周边缘切成若干小块，只要两张图存在多个边缘块像素完全一致，
就认为它们出自同一张 CG（同一底图的修改版），归入同一个文件夹；画面中间主体不参与判定。

依赖：Python 3.8+ 、Pillow 、numpy
    pip install pillow numpy

四个子命令：
    scan    提取边缘特征并聚类，产出分组结果 JSON（只读，不动文件）
    plan    由分组结果生成搬运蓝图，打印预览（只读）
    apply   按蓝图实际搬运文件，并写入撤销历史（默认试运行，加 --execute 才动文件）
    undo    按历史记录把文件移回原位

示例：
    python edge_group.py scan  "D:/Photos/ponnyu12" -o groups.json
    python edge_group.py plan  groups.json
    python edge_group.py apply groups.json --execute
    python edge_group.py undo  --latest
"""

import argparse
import json
import os
import re
import shutil
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------- 依赖检查

MISSING = []
try:
    import numpy as np
except ImportError:
    np = None
    MISSING.append("numpy")
try:
    from PIL import Image
except ImportError:
    Image = None
    MISSING.append("Pillow")

if MISSING:
    sys.stderr.write(
        "\n[缺少依赖] 请先安装：\n"
        "    pip install " + " ".join(MISSING) + "\n"
        "    （Pillow 提供图片解码，numpy 提供矩阵运算）\n\n"
    )
    sys.exit(2)

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif")


# ---------------------------------------------------------------- 基础工具

def log(msg):
    print(msg, flush=True)


def collect_images(root, recursive=False, exts=IMG_EXT):
    """收集 root 下的图片，返回相对路径列表"""
    out = []
    if recursive:
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.lower().endswith(exts):
                    out.append(os.path.relpath(os.path.join(dirpath, f), root))
    else:
        for f in os.listdir(root):
            p = os.path.join(root, f)
            if os.path.isfile(p) and f.lower().endswith(exts):
                out.append(f)
    return sorted(out)


def to_rgb_white(path):
    """读图并合成白底 RGB（处理透明 PNG，避免透明区被当作黑块）"""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    else:
        im = im.convert("RGB")
    return im


# ---------------------------------------------------------------- 特征提取

def edge_features(path, norm_width=600, strip=0.10, blocks=8, block_size=6,
                  min_block_std=0.035):
    """
    返回 (feats[blocks*4, block_size*block_size*3], valid[blocks*4])
    边缘块按「上、下、左、右」顺序排列，每条边沿长边等分成 blocks 块。
    valid=0 表示该块是纯色空块（无信息），不参与匹配，避免白底把无关图片连成一片。
    """
    im = to_rgb_white(path)
    w, h = im.size
    nw = max(8, int(norm_width))
    nh = max(8, int(round(h * nw / float(w))))
    im = im.resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    bt = max(3, int(round(min(nw, nh) * float(strip))))

    strips = [
        arr[0:bt, :, :],            # 上
        arr[nh - bt:nh, :, :],      # 下
        arr[:, 0:bt, :],            # 左
        arr[:, nw - bt:nw, :],      # 右
    ]

    dim = block_size * block_size * 3
    feats = np.zeros((blocks * 4, dim), dtype=np.float32)
    valid = np.zeros(blocks * 4, dtype=np.uint8)

    k = 0
    for s in strips:
        if s.shape[0] < 3 or s.shape[1] < 3:
            k += blocks
            continue
        vertical = s.shape[0] >= s.shape[1]      # 条带长边是否为竖直方向
        long_len = s.shape[0] if vertical else s.shape[1]
        step = long_len / float(blocks)
        for b in range(blocks):
            a0 = int(b * step)
            a1 = int((b + 1) * step)
            piece = s[a0:a1, :, :] if vertical else s[:, a0:a1, :]
            if piece.shape[0] < 2 or piece.shape[1] < 2:
                k += 1
                continue
            small = Image.fromarray((piece * 255).astype(np.uint8))
            small = small.resize((block_size, block_size), Image.BILINEAR)
            vec = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
            feats[k] = vec
            valid[k] = 1 if float(vec.std()) > float(min_block_std) else 0
            k += 1
    return feats, valid


# ---------------------------------------------------------------- 匹配与聚类

def match_count(feats, valid, eps=0.02, chunk=512):
    """两两图片的「完全一致边缘块」数量矩阵（int16）"""
    n, nblk, dim = feats.shape
    cnt = np.zeros((n, n), dtype=np.int16)
    sq = (feats ** 2).sum(axis=2)                  # n x nblk
    for p in range(nblk):
        X = feats[:, p, :]
        vp = valid[:, p]
        valid_pairs = (vp[:, None] > 0) & (vp[None, :] > 0)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            d2 = sq[s:e, p][:, None] + sq[:, p][None, :] - 2.0 * (X[s:e] @ X.T)
            np.maximum(d2, 0, out=d2)
            rms = np.sqrt(d2 / float(dim))
            hit = (rms < eps) & valid_pairs[s:e]
            cnt[s:e] += hit.astype(np.int16)
    np.fill_diagonal(cnt, 0)
    return cnt


def components(cnt, min_match=2):
    """按「一致块数 >= min_match」连边，取连通分量（同名版本链会自然合并）"""
    n = cnt.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.where(np.triu(cnt >= int(min_match), 1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    bucket = {}
    for i in range(n):
        bucket.setdefault(find(i), []).append(i)
    return sorted(bucket.values(), key=len, reverse=True)


def tone_name(rgb):
    r, g, b = [float(x) for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 0.06:
        return "灰白调" if mx > 0.6 else ("深灰调" if mx < 0.3 else "灰调")
    if r >= g and r >= b:
        if g > b:
            return "暖橙调" if g > r * 0.75 else "红色调"
        return "红粉调" if g > r * 0.6 else "品红调"
    if g >= r and g >= b:
        return "绿色调"
    return "蓝色调" if r < g * 0.8 else "紫色调"


def shape_name(ar):
    if ar < 0.9:
        return "竖幅"
    if ar > 1.15:
        return "横幅"
    return "方图"


# ---------------------------------------------------------------- 子命令：scan

def cmd_scan(args):
    root = os.path.abspath(args.dir)
    if not os.path.isdir(root):
        log(f"[错误] 目录不存在或不可访问：{root}")
        return 1

    files = collect_images(root, args.recursive)
    log(f"[1/3] 在 {root} 找到 {len(files)} 张图片（递归={args.recursive}）")
    if not files:
        log("[提示] 没有可处理的图片，检查路径或扩展名过滤")
        return 1

    feats_all, valid_all, keep, fails = [], [], [], []
    t0 = time.time()
    for i, rel in enumerate(files):
        p = os.path.join(root, rel)
        try:
            f, v = edge_features(
                p,
                norm_width=args.norm_width,
                strip=args.strip,
                blocks=args.blocks,
                block_size=args.block_size,
                min_block_std=args.min_block_std,
            )
        except Exception as exc:                     # 坏图不影响整体
            fails.append({"file": rel, "error": str(exc)[:120]})
            continue
        feats_all.append(f)
        valid_all.append(v)
        keep.append(rel)
        if (i + 1) % 50 == 0:
            log(f"      已处理 {i + 1}/{len(files)}（{time.time() - t0:.0f}s）")

    if not keep:
        log("[错误] 所有图片都无法解码")
        return 1
    feats = np.array(feats_all, dtype=np.float32)
    valid = np.array(valid_all, dtype=np.uint8)
    log(f"[2/3] 边缘块特征完成：{len(keep)} 张成功，{len(fails)} 张失败，"
        f"每张 {feats.shape[1]} 块 x {feats.shape[2]} 维，耗时 {time.time() - t0:.0f}s")

    if len(keep) > args.max_images:
        log(f"[中止] 图片数 {len(keep)} 超过 --max-images {args.max_images}；"
            f"两两匹配内存开销随张数平方增长，请调大上限或先分批处理")
        return 1

    cnt = match_count(feats, valid, eps=args.eps)
    iu = np.triu_indices(len(keep), 1)
    pair = cnt[iu]
    log(f"[3/3] 两两匹配完成：共 {pair.size} 对，其中有边缘块一致的 {int((pair > 0).sum())} 对，"
        f"一致块数最大值 {int(pair.max()) if pair.size else 0}")

    groups = components(cnt, args.min_match)

    # 组装分组结果
    out_groups = []
    multi = [g for g in groups if len(g) > 1]
    singles = [i for g in groups if len(g) == 1 for i in g]
    idx = 0
    for g in sorted(multi, key=len, reverse=True):
        idx += 1
        rgb = feats[g].reshape(-1, feats.shape[2]).mean(axis=0).reshape(-1, 3).mean(axis=0)
        sizes = []
        for i in g:
            try:
                with Image.open(os.path.join(root, keep[i])) as im:
                    sizes.append(im.size[0] / float(im.size[1]))
            except Exception:
                pass
        ar = sum(sizes) / len(sizes) if sizes else 1.0
        name = f"{args.prefix}{idx:02d}_{tone_name(rgb)}_{shape_name(ar)}_{len(g)}张"

        ii = np.array(g)
        sub = cnt[np.ix_(ii, ii)]
        v = sub[np.triu_indices(len(g), 1)]
        out_groups.append({
            "name": name,
            "files": sorted(keep[i] for i in g),
            "count": len(g),
            "edge_rgb": [round(float(x), 3) for x in rgb],
            "aspect_ratio": round(float(ar), 3),
            "match_blocks_mean": round(float(v.mean()), 2),
            "match_blocks_min": int(v.min()),
        })
    if singles:
        name = f"{args.prefix}独立单图_{len(singles)}张"
        out_groups.append({
            "name": name,
            "files": sorted(keep[i] for i in singles),
            "count": len(singles),
            "note": "组内无任何边缘块一致",
        })

    result = {
        "root": root,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": {
            "norm_width": args.norm_width, "strip": args.strip, "blocks": args.blocks,
            "block_size": args.block_size, "eps": args.eps, "min_match": args.min_match,
            "min_block_std": args.min_block_std, "recursive": args.recursive, "ext": args.ext,
        },
        "total_images": len(keep),
        "failed_images": fails,
        "groups": out_groups,
    }
    outp = os.path.abspath(args.output)
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)

    log("")
    log(f"{'分组目录':<34}{'张数':>5}{'一致块均值/最小':>18}{'宽高比':>8}")
    log("-" * 70)
    for g in out_groups:
        if "match_blocks_mean" in g:
            stat = f"{g['match_blocks_mean']}/{g['match_blocks_min']}"
        else:
            stat = "-"
        log(f"{g['name']:<34}{g['count']:>5}{stat:>18}{g.get('aspect_ratio', '-'):>8}")
    log("-" * 70)
    log(f"共 {len(out_groups)} 个分组，覆盖 {sum(g['count'] for g in out_groups)} 张图片")
    log(f"[完成] 分组结果已写入：{outp}")
    log(f"       下一步：python {os.path.basename(__file__)} plan \"{outp}\"")
    return 0


# ---------------------------------------------------------------- 子命令：plan

def cmd_plan(args):
    data = json.load(open(args.groups, encoding="utf-8"))
    root = data["root"]
    total = 0
    log(f"源目录：{root}")
    log(f"{'目标文件夹':<34}{'张数':>5}  来源示例")
    log("-" * 78)
    for g in data["groups"]:
        files = g["files"]
        total += len(files)
        sample = files[0] if files else "-"
        log(f"{g['name']:<34}{len(files):>5}  {sample}")
    log("-" * 78)
    log(f"合计 {total} 张 -> {len(data['groups'])} 个文件夹")
    pend = [os.path.join(root, f) for g in data["groups"] for f in g["files"]
            if not os.path.isfile(os.path.join(root, f))]
    if pend:
        log(f"[警告] 有 {len(pend)} 条源文件已不存在（可能已被移动），示例：{pend[:3]}")
    log("")
    log("这是预览。确认无误后执行：")
    log(f"    python {os.path.basename(__file__)} apply \"{args.groups}\" --execute")
    return 0


# ---------------------------------------------------------------- 子命令：apply

def hist_dir():
    return os.path.join(os.path.expanduser("~"), ".edge_group", "history")


def unique_target(dirpath, name):
    """目标已存在同名文件时追加 _(n)，绝不覆盖"""
    base, ext = os.path.splitext(name)
    cand = os.path.join(dirpath, name)
    if not os.path.exists(cand):
        return cand
    n = 1
    while True:
        cand = os.path.join(dirpath, f"{base}_({n}){ext}")
        if not os.path.exists(cand):
            return cand
        n += 1


def cmd_apply(args):
    data = json.load(open(args.groups, encoding="utf-8"))
    root = data["root"]
    if not os.path.isdir(root):
        log(f"[错误] 源目录不存在：{root}")
        return 1

    moves = []
    for g in data["groups"]:
        for rel in g["files"]:
            src = os.path.join(root, rel)
            if not os.path.isfile(src):
                moves.append({"src": src, "dst": None, "status": "missing"})
                continue
            dst = os.path.join(root, g["name"], os.path.basename(rel))
            moves.append({"src": src, "dst": dst, "status": "ready"})

    ready = [m for m in moves if m["status"] == "ready"]
    missing = [m for m in moves if m["status"] == "missing"]
    log(f"待搬运 {len(ready)} 项，源文件缺失 {len(missing)} 项，目标根目录 {root}")

    if not args.execute:
        for m in ready[:args.preview]:
            log(f"  {os.path.relpath(m['src'], root)}  ->  "
                f"{os.path.relpath(m['dst'], root)}")
        if len(ready) > args.preview:
            log(f"  ...（仅显示前 {args.preview} 条，共 {len(ready)} 条）")
        log("")
        log("[试运行] 未移动任何文件。确认后加 --execute 真正执行。")
        return 0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(hist_dir(), exist_ok=True)
    hist_path = os.path.join(hist_dir(), f"{stamp}_edge_group.jsonl")

    moved, failed = [], []
    with open(hist_path, "w", encoding="utf-8") as hf:
        hf.write(json.dumps({
            "_meta": {
                "root": root,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "params": data.get("params", {}),
                "groups_file": os.path.abspath(args.groups),
            }
        }, ensure_ascii=False) + "\n")

        for i, m in enumerate(ready, 1):
            try:
                os.makedirs(os.path.dirname(m["dst"]), exist_ok=True)
                dst = unique_target(os.path.dirname(m["dst"]), os.path.basename(m["dst"]))
                size_before = os.path.getsize(m["src"])
                shutil.move(m["src"], dst)
                ok = (not os.path.exists(m["src"])) and os.path.exists(dst) \
                     and os.path.getsize(dst) == size_before
                if not ok:
                    failed.append({"src": m["src"], "dst": dst, "error": "移动后校验不一致"})
                    continue
                moved.append({"src": m["src"], "dst": dst})
                hf.write(json.dumps({"src": m["src"], "dst": dst}, ensure_ascii=False) + "\n")
                hf.flush()
            except Exception as exc:
                failed.append({"src": m["src"], "error": str(exc)[:200]})
            if i % 100 == 0:
                log(f"      已搬运 {i}/{len(ready)}")

    log("")
    log(f"[完成] 成功 {len(moved)}，失败 {len(failed)}，源缺失 {len(missing)}")
    for f in failed[:10]:
        log(f"  [失败] {f['src']} -> {f.get('error')}")
    log(f"撤销历史：{hist_path}")
    log(f"如需还原：python {os.path.basename(__file__)} undo --history \"{hist_path}\"")
    return 0 if not failed else 1


# ---------------------------------------------------------------- 子命令：undo

def latest_history():
    d = hist_dir()
    if not os.path.isdir(d):
        return None
    files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jsonl")]
    return max(files, key=os.path.getmtime) if files else None


def cmd_undo(args):
    path = args.history or latest_history()
    if not path or not os.path.isfile(path):
        log("[错误] 找不到撤销历史文件")
        return 1

    entries = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "_meta" in obj:
                continue
            entries.append(obj)

    ok, conflict, notfound = [], [], []
    for e in entries:
        src, dst = e.get("src"), e.get("dst")
        if not dst or not os.path.exists(dst):
            notfound.append(e)
            continue
        if os.path.exists(src):
            conflict.append(e)          # 原位已被占用，绝不覆盖
            continue
        if not args.execute:
            ok.append(e)
            continue
        try:
            os.makedirs(os.path.dirname(src), exist_ok=True)
            shutil.move(dst, src)
            ok.append(e)
        except Exception as exc:
            conflict.append({"src": src, "dst": dst, "error": str(exc)[:120]})

    mode = "试运行" if not args.execute else "已执行"
    log(f"[{mode}] 可还原 {len(ok)} 项，冲突 {len(conflict)} 项，原文件缺失 {len(notfound)} 项")
    for e in ok[:10]:
        log(f"  {e['dst']}  ->  {e['src']}")
    if len(ok) > 10:
        log(f"  ...（共 {len(ok)} 项）")
    if conflict:
        for c in conflict[:5]:
            log(f"  [冲突-跳过] {c.get('src')}")
    if not args.execute:
        log("")
        log("加 --execute 真正执行还原。")
    return 0


# ---------------------------------------------------------------- CLI

def build_parser():
    p = argparse.ArgumentParser(
        prog="edge_group.py",
        description="按图片四周边缘分块相似度归类：边缘多块完全一致即视为同一 CG，归入同一文件夹。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "常用流程：\n"
            "  scan -> plan -> apply(--execute)  归类并搬运\n"
            "  undo --latest                     撤销最近一次搬运\n"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="提取边缘特征并聚类，输出分组结果（只读）")
    s.add_argument("dir", help="目标目录，例如 D:/Photos/ponnyu12")
    s.add_argument("-o", "--output", default="groups.json", help="分组结果输出路径，默认 groups.json")
    s.add_argument("--recursive", action="store_true", help="递归处理子目录中的图片")
    s.add_argument("--prefix", default="边缘组", help="新文件夹名前缀，默认「边缘组」")
    s.add_argument("--strip", type=float, default=0.10,
                   help="边缘条带厚度占短边的比例，默认 0.10")
    s.add_argument("--blocks", type=int, default=8,
                   help="每条边切成的块数，默认 8（四边共 4x8 块）")
    s.add_argument("--block-size", type=int, default=6,
                   help="每块缩略为 NxN 像素后比对，默认 6")
    s.add_argument("--norm-width", type=int, default=600,
                   help="比对前统一缩放到该宽度，默认 600")
    s.add_argument("--eps", type=float, default=0.02,
                   help="判定两块「完全一致」的像素均方根差阈值，默认 0.02")
    s.add_argument("--min-match", type=int, default=2,
                   help="判定两图同源所需的最少一致块数，默认 2")
    s.add_argument("--min-block-std", type=float, default=0.035,
                   help="块内标准差低于该值视为纯色空块、不参与匹配，默认 0.035")
    s.add_argument("--ext", default=",".join(IMG_EXT),
                   help="参与处理的扩展名，逗号分隔")
    s.add_argument("--max-images", type=int, default=8000,
                   help="图片张数上限保护，默认 8000（内存随张数平方增长）")
    s.set_defaults(func=cmd_scan)

    q = sub.add_parser("plan", help="查看分组结果生成的搬运预览（只读）")
    q.add_argument("groups", help="scan 输出的分组结果 JSON")
    q.set_defaults(func=cmd_plan)

    a = sub.add_parser("apply", help="执行搬运（默认试运行，加 --execute 才动文件）")
    a.add_argument("groups", help="scan 输出的分组结果 JSON")
    a.add_argument("--execute", action="store_true", help="真正移动文件")
    a.add_argument("--preview", type=int, default=20, help="试运行时打印的条目数，默认 20")
    a.set_defaults(func=cmd_apply)

    u = sub.add_parser("undo", help="按历史记录还原（默认试运行）")
    u.add_argument("--history", help="指定历史 jsonl 路径；省略则取最近一次")
    u.add_argument("--latest", action="store_true", help="使用最近一次历史记录")
    u.add_argument("--execute", action="store_true", help="真正执行还原")
    u.set_defaults(func=cmd_undo)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "ext", None):
        args.ext = tuple(
            e.strip() if e.strip().startswith(".") else "." + e.strip()
            for e in str(args.ext).split(",") if e.strip()
        )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
