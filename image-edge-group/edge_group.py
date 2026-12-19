#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
edge_group.py — 图片「内容去重 + 四周边缘分块相似」归类工具（单文件 CLI）

两件事：
1) 去重：用内容哈希识别完全相同的重复图片，重复项归入独立子文件夹（不删除任何文件），
   并可输出「近重复（感知哈希）」候选清单供人工复核。
2) 归类：把四周边缘切块比对，边缘存在多块完全一致即视为同一 CG，归入同一文件夹。

依赖：Python 3.8+ 、Pillow 、numpy
    pip install pillow numpy

子命令：
    dedup    只做去重扫描，输出重复清单与近重复候选（只读）
    scan     去重 + 边缘分块聚类，产出分组结果 JSON（只读）
    plan     由分组结果生成搬运预览（只读）
    apply    按结果实际搬运，并写入撤销历史（默认试运行，加 --execute 才动文件）
    undo     按历史记录把文件移回原位（默认试运行）

示例：
    python edge_group.py dedup "D:/Photos/xxx" --near-dup
    python edge_group.py scan  "D:/Photos/xxx" --recursive -o groups.json
    python edge_group.py apply groups.json --execute
    python edge_group.py undo  --latest --execute
"""

import argparse
import hashlib
import json
import os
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

try:                                   # 允许读取被截断/不完整的 JPEG，避免整张图被跳过
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except Exception:
    pass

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
    """收集 root 下的图片，返回相对 root 的路径列表"""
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


def to_rgb_white(path, draft_width=None):
    """读图并合成白底 RGB；JPEG 走 draft 降采样解码以大幅提速"""
    im = Image.open(path)
    if draft_width and (im.format or "").upper() == "JPEG":
        try:                                   # 解码阶段直接降采样，精度足够做边缘比对
            im.draft("RGB", (int(draft_width), int(draft_width) * 2))
        except Exception:
            pass
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    else:
        im = im.convert("RGB")
    return im


# ---------------------------------------------------------------- 内容去重

def content_hash(path, chunk=1 << 20):
    """整文件 blake2b-128；不同文件名但字节完全相同 -> 哈希相同"""
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def hash_images(root, files, skip_big=0):
    """
    计算内容哈希。先按文件大小分桶，只有同大小的文件才真正读字节算哈希，
    避免把整目录的图全部读一遍。返回 {rel: hash or None}, 失败列表。
    """
    by_size = {}
    fails = []
    for rel in files:
        p = os.path.join(root, rel)
        try:
            sz = os.path.getsize(p)
        except Exception as exc:
            fails.append({"file": rel, "error": "读取大小失败: %s" % str(exc)[:80]})
            continue
        by_size.setdefault(sz, []).append(rel)

    hashes, t0 = {}, time.time()
    done = 0
    for sz, rels in by_size.items():
        if len(rels) == 1:                     # 尺寸唯一的文件不可能有完全重复，跳过读取
            hashes[rels[0]] = "size:%d:%s" % (sz, rels[0])
            done += 1
            continue
        for rel in rels:
            try:
                hashes[rel] = content_hash(os.path.join(root, rel))
            except Exception as exc:
                hashes[rel] = None
                fails.append({"file": rel, "error": "哈希失败: %s" % str(exc)[:80]})
            done += 1
            if done % 100 == 0:
                log("      哈希计算 %d/%d（%.0fs）" % (done, len(files), time.time() - t0))
    return hashes, fails


def depth_of(rel):
    return rel.count(os.sep) + rel.count("/")


def pick_keeper(rels, keep_mode="top"):
    """同内容多文件时决定保留哪一个；其余视为重复"""
    if keep_mode == "first":
        return sorted(rels)[0]
    # top：目录层级最浅优先（优先留在原主目录），其次文件名短，最后字典序
    return sorted(rels, key=lambda r: (depth_of(r), len(os.path.basename(r)), r))[0]


def exact_dup_groups(hashes, keep_mode="top"):
    """返回 [(keeper, [dups...]), ...]"""
    buckets = {}
    for rel, h in hashes.items():
        if h:
            buckets.setdefault(h, []).append(rel)
    out = []
    for h, rels in buckets.items():
        if len(rels) < 2:
            continue
        keeper = pick_keeper(rels, keep_mode)
        dups = [r for r in sorted(rels) if r != keeper]
        out.append((keeper, dups))
    out.sort(key=lambda x: (-len(x[1]), x[0]))
    return out


def dhash64(path, draft_width=256):
    """64 位差分感知哈希，用于「近重复」候选（不同画质/尺寸/轻微裁剪）"""
    im = to_rgb_white(path, draft_width=draft_width).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = 0
    for v in (a[:, 1:] > a[:, :-1]).reshape(-1):
        bits = (bits << 1) | int(v)
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


def near_dup_pairs(root, rels, max_dist=6, limit=500, strict=True, size_tol=0.05):
    """
    对给定文件集做感知哈希两两比对，返回距离 <= max_dist 的候选对。
    strict=True（默认）时额外要求像素尺寸完全相同、文件体积差 <= size_tol，
    否则同一张 CG 的不同差分版会被大量误判为“近重复”，清单噪声过大。
    """
    info = {}
    for rel in rels:
        path = os.path.join(root, rel)
        try:
            h = dhash64(path)
        except Exception:
            continue
        try:
            with Image.open(path) as im:
                size = im.size
            fsize = os.path.getsize(path)
        except Exception:
            size, fsize = None, None
        info[rel] = (h, size, fsize)

    items = sorted(info.items())
    pairs = []
    for i in range(len(items)):
        ri, (hi, si, bi) = items[i]
        for j in range(i + 1, len(items)):
            rj, (hj, sj, bj) = items[j]
            if strict:
                if si is None or sj is None or si != sj or bi is None or bj is None:
                    continue
                if abs(bi - bj) > size_tol * max(bi, bj):
                    continue
            d = hamming(hi, hj)
            if d <= max_dist:
                pairs.append({"a": ri, "b": rj, "distance": d,
                              "pixel_size": list(si) if si else None,
                              "bytes_a": bi, "bytes_b": bj})
                if len(pairs) >= limit:
                    pairs.sort(key=lambda x: x["distance"])
                    return pairs
    pairs.sort(key=lambda x: x["distance"])
    return pairs


# ---------------------------------------------------------------- 边缘特征

def edge_features(path, norm_width=600, strip=0.10, blocks=8, block_size=6,
                  min_block_std=0.035):
    """
    返回 (feats[blocks*4, block_size*block_size*3], valid[blocks*4])
    边缘块按「上、下、左、右」排列，每条边沿长边等分 blocks 块。
    valid=0 表示纯色空块，不参与匹配（防止白底把无关图片连成一片）。
    """
    im = to_rgb_white(path, draft_width=max(200, norm_width * 2))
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
        vertical = s.shape[0] >= s.shape[1]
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
    sq = (feats ** 2).sum(axis=2)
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
    """按「一致块数 >= min_match」连边，取连通分量（版本链自动合并）"""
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


# ---------------------------------------------------------------- 子命令：dedup

def cmd_dedup(args):
    root = os.path.abspath(args.dir)
    if not os.path.isdir(root):
        log("[错误] 目录不存在或不可访问：%s" % root)
        return 1

    files = collect_images(root, args.recursive, args.ext)
    log("[1/3] %s 下找到 %d 张图片（递归=%s）" % (root, len(files), args.recursive))
    if not files:
        return 1

    hashes, fails = hash_images(root, files)
    dups = exact_dup_groups(hashes, args.keep)
    dup_total = sum(len(d) for _k, d in dups)
    log("[2/3] 内容哈希完成：%d 张参与，%d 张读取失败" % (len(files), len(fails)))
    log("      完全重复：%d 组，冗余副本 %d 张，去重后唯一图片 %d 张"
        % (len(dups), dup_total, len(files) - dup_total))

    out = {
        "root": root,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_images": len(files),
        "unique_images": len(files) - dup_total,
        "dup_group_count": len(dups),
        "dup_file_count": dup_total,
        "keep_mode": args.keep,
        "exact_duplicate_groups": [
            {"keeper": k, "duplicates": d, "count": len(d) + 1,
             "size": os.path.getsize(os.path.join(root, k)) if os.path.isfile(os.path.join(root, k)) else None}
            for k, d in dups
        ],
        "failed": fails,
        "near_duplicates": [],
    }

    if args.near_dup:
        keepers = [k for k, _d in dups]
        singles = [r for r, h in hashes.items()
                   if h and not any(r in d for _k, d in dups)]
        pool = sorted(set(singles) | set(keepers))
        log("[3/3] 近重复候选计算中（%d 张，汉明距离 <= %d）..." % (len(pool), args.near_dist))
        out["near_duplicates"] = near_dup_pairs(root, pool, args.near_dist, args.near_limit,
                                                  strict=not getattr(args, "near_loose", False))
        log("      近重复候选 %d 对（非完全相同，需人工复核）" % len(out["near_duplicates"]))

    outp = os.path.abspath(args.output)
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    log("")
    log("%-46s%-8s%s" % ("重复组（保留 -> 副本数）", "大小MB", "副本示例"))
    log("-" * 84)
    for g in out["exact_duplicate_groups"][:args.preview]:
        mb = (g["size"] or 0) / 1048576.0
        log("%-46s%-8.1f%s" % (g["keeper"][:44], mb, g["duplicates"][0][:30]))
    if len(out["exact_duplicate_groups"]) > args.preview:
        log("...（共 %d 组，仅显示前 %d 组）" % (len(out["exact_duplicate_groups"]), args.preview))
    log("-" * 84)
    log("[完成] 去重清单已写入：%s" % outp)
    return 0


# ---------------------------------------------------------------- 子命令：scan

def cmd_scan(args):
    root = os.path.abspath(args.dir)
    if not os.path.isdir(root):
        log("[错误] 目录不存在或不可访问：%s" % root)
        return 1

    files = collect_images(root, args.recursive, args.ext)
    log("[1/4] 在 %s 找到 %d 张图片（递归=%s）" % (root, len(files), args.recursive))
    if not files:
        log("[提示] 没有可处理的图片，检查路径或扩展名过滤")
        return 1
    if len(files) > args.max_images:
        log("[中止] 图片数 %d 超过 --max-images %d；两两匹配开销随张数平方增长，请分批"
            % (len(files), args.max_images))
        return 1

    # ---- 1. 去重
    dedup_info = {"enabled": not args.no_dedup, "dup_group_count": 0, "dup_file_count": 0,
                  "groups": []}
    dup_groups = []
    candidates = list(files)
    if not args.no_dedup:
        hashes, hash_fails = hash_images(root, files)
        dup_groups = exact_dup_groups(hashes, args.keep)
        dup_total = sum(len(d) for _k, d in dup_groups)
        keepers = set(k for k, _d in dup_groups)
        dupset = set(r for _k, d in dup_groups for r in d)
        candidates = [r for r in files if r not in dupset]
        dedup_info.update({
            "dup_group_count": len(dup_groups),
            "dup_file_count": dup_total,
            "unique_images": len(candidates),
            "groups": [{"keeper": k, "duplicates": d} for k, d in dup_groups],
            "failed": hash_fails,
        })
        log("[2/4] 去重完成：完全重复 %d 组 / 冗余副本 %d 张；进入边缘分类 %d 张"
            % (len(dup_groups), dup_total, len(candidates)))
    else:
        log("[2/4] 已按 --no-dedup 跳过去重，全部 %d 张进入边缘分类" % len(candidates))

    # ---- 2. 边缘特征（只对去重后的代表图计算）
    feats_all, valid_all, keep, fails = [], [], [], []
    t0 = time.time()
    for i, rel in enumerate(candidates):
        try:
            f, v = edge_features(
                os.path.join(root, rel),
                norm_width=args.norm_width, strip=args.strip, blocks=args.blocks,
                block_size=args.block_size, min_block_std=args.min_block_std,
            )
        except Exception as exc:
            fails.append({"file": rel, "error": str(exc)[:120]})
            continue
        feats_all.append(f)
        valid_all.append(v)
        keep.append(rel)
        if (i + 1) % 50 == 0:
            log("      已处理 %d/%d（%.0fs）" % (i + 1, len(candidates), time.time() - t0))

    if not keep:
        log("[错误] 所有图片都无法解码")
        return 1
    feats = np.array(feats_all, dtype=np.float32)
    valid = np.array(valid_all, dtype=np.uint8)
    log("[3/4] 边缘块特征完成：%d 张成功，%d 张失败，每张 %d 块 x %d 维，耗时 %.0fs"
        % (len(keep), len(fails), feats.shape[1], feats.shape[2], time.time() - t0))

    cnt = match_count(feats, valid, eps=args.eps)
    iu = np.triu_indices(len(keep), 1)
    pair = cnt[iu]
    log("      两两匹配：共 %d 对，有边缘块一致的 %d 对，一致块数最大 %d"
        % (pair.size, int((pair > 0).sum()), int(pair.max()) if pair.size else 0))

    groups = components(cnt, args.min_match)

    # ---- 3. 组装分组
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
        name = "%s%02d_%s_%s_%d张" % (args.prefix, idx, tone_name(rgb), shape_name(ar), len(g))
        ii = np.array(g)
        sub = cnt[np.ix_(ii, ii)]
        v = sub[np.triu_indices(len(g), 1)]
        out_groups.append({
            "name": name, "kind": "edge",
            "files": sorted(keep[i] for i in g),
            "count": len(g),
            "edge_rgb": [round(float(x), 3) for x in rgb],
            "aspect_ratio": round(float(ar), 3),
            "match_blocks_mean": round(float(v.mean()), 2),
            "match_blocks_min": int(v.min()),
        })
    if singles:
        out_groups.append({
            "name": "%s独立单图_%d张" % (args.prefix, len(singles)), "kind": "single",
            "files": sorted(keep[i] for i in singles), "count": len(singles),
            "note": "无任何一致边缘块",
        })

    # ---- 重复项集中归入独立子文件夹（不删除）
    dup_files_all = []
    for g in dup_groups:
        dup_files_all += g[1]
    if dup_files_all:
        out_groups.append({
            "name": "%s重复文件_%d张" % (args.prefix, len(dup_files_all)), "kind": "dup",
            "files": sorted(dup_files_all), "count": len(dup_files_all),
            "note": "内容完全相同的冗余副本；保留的那一份已进入相似分组",
            "keeper_of": {d: k for k, ds in dup_groups for d in ds},
        })

    # ---- 近重复候选（可选）
    near = []
    if args.near_dup:
        log("      近重复候选计算中（%d 张，汉明距离 <= %d）..." % (len(keep), args.near_dist))
        near = near_dup_pairs(root, keep, args.near_dist, args.near_limit,
                              strict=not getattr(args, "near_loose", False))

    result = {
        "root": root,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": {
            "norm_width": args.norm_width, "strip": args.strip, "blocks": args.blocks,
            "block_size": args.block_size, "eps": args.eps, "min_match": args.min_match,
            "min_block_std": args.min_block_std, "recursive": args.recursive,
            "ext": list(args.ext), "dedup": not args.no_dedup, "keep_mode": args.keep,
        },
        "total_images": len(files),
        "dedup": dedup_info,
        "classified_images": len(keep),
        "failed_images": fails,
        "near_duplicates": near,
        "groups": out_groups,
    }
    outp = os.path.abspath(args.output)
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)

    # ---- 4. 报告
    log("[4/4] 分组结果")
    log("")
    log("%-40s%-6s%-8s%s" % ("分组目录", "类型", "张数", "一致块均值/最小"))
    log("-" * 76)
    kind_cn = {"edge": "相似组", "single": "单图", "dup": "重复项"}
    for g in out_groups:
        stat = ("%.2f/%d" % (g["match_blocks_mean"], g["match_blocks_min"])
                if "match_blocks_mean" in g else "-")
        log("%-40s%-6s%-8d%s" % (g["name"], kind_cn.get(g["kind"], ""), g["count"], stat))
    log("-" * 76)
    log("总计 %d 张图片：去重冗余 %d 张 -> 重复文件夹；其余 %d 张 -> %d 个分组"
        % (len(files), len(dup_files_all), len(keep), len([g for g in out_groups if g["kind"] != "dup"])))
    log("[完成] 结果已写入：%s" % outp)
    log("       下一步预览：python %s plan \"%s\"" % (os.path.basename(__file__), outp))
    return 0


# ---------------------------------------------------------------- 子命令：plan

def cmd_plan(args):
    data = json.load(open(args.groups, encoding="utf-8"))
    root = data["root"]
    total = 0
    log("源目录：%s" % root)
    dd = data.get("dedup", {})
    if dd and dd.get("enabled"):
        log("去重：完全重复 %d 组 / 冗余副本 %d 张（不删除，集中移入重复文件夹）"
            % (dd.get("dup_group_count", 0), dd.get("dup_file_count", 0)))
    log("")
    log("%-40s%-6s%s" % ("目标文件夹", "张数", "来源示例"))
    log("-" * 80)
    for g in data["groups"]:
        files = g["files"]
        total += len(files)
        log("%-40s%-6d%s" % (g["name"], len(files), files[0] if files else "-"))
    log("-" * 80)
    log("合计 %d 张 -> %d 个文件夹" % (total, len(data["groups"])))
    pend = [os.path.join(root, f) for g in data["groups"] for f in g["files"]
            if not os.path.isfile(os.path.join(root, f))]
    if pend:
        log("[警告] 有 %d 条源文件已不存在（可能已被移动），示例：%s" % (len(pend), pend[:3]))
    log("")
    log("当前为预览，未移动任何文件。确认后执行：")
    log("    python %s apply \"%s\" --execute" % (os.path.basename(__file__), args.groups))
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
        cand = os.path.join(dirpath, "%s_(%d)%s" % (base, n, ext))
        if not os.path.exists(cand):
            return cand
        n += 1


def resolve_group_dirs(root, groups):
    """
    计算每个分组的实际目标目录名：若同名目录已存在且非空，追加 _2/_3，
    避免与上一次整理结果混装。
    """
    mapping = {}
    for g in groups:
        name = g["name"]
        cand = os.path.join(root, name)
        n = 1
        while os.path.isdir(cand) and os.listdir(cand):
            n += 1
            cand = os.path.join(root, "%s_%d" % (name, n))
        mapping[name] = cand
    return mapping


def cmd_apply(args):
    data = json.load(open(args.groups, encoding="utf-8"))
    root = data["root"]
    if not os.path.isdir(root):
        log("[错误] 源目录不存在：%s" % root)
        return 1

    dirs = resolve_group_dirs(root, data["groups"])
    moves = []
    for g in data["groups"]:
        for rel in g["files"]:
            src = os.path.join(root, rel)
            if not os.path.isfile(src):
                moves.append({"src": src, "dst": None, "status": "missing", "group": g["name"]})
                continue
            dst = os.path.join(dirs[g["name"]], os.path.basename(rel))
            moves.append({"src": src, "dst": dst, "status": "ready", "group": g["name"]})

    ready = [m for m in moves if m["status"] == "ready"]
    missing = [m for m in moves if m["status"] == "missing"]
    log("待搬运 %d 项，源文件缺失 %d 项，目标根目录 %s" % (len(ready), len(missing), root))
    for g in data["groups"]:
        n = len([m for m in ready if m["group"] == g["name"]])
        if n:
            log("  %-40s%4d 张 -> %s" % (g["name"], n, os.path.basename(dirs[g["name"]])))

    if not args.execute:
        log("")
        for m in ready[:args.preview]:
            log("  %s  ->  %s" % (os.path.relpath(m["src"], root), os.path.relpath(m["dst"], root)))
        if len(ready) > args.preview:
            log("  ...（仅显示前 %d 条，共 %d 条）" % (args.preview, len(ready)))
        log("")
        log("[试运行] 未移动任何文件。确认后加 --execute 真正执行。")
        log("撤销历史将写入：%s" % os.path.join(hist_dir(), "<时间戳>_edge_group.jsonl"))
        return 0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(hist_dir(), exist_ok=True)
    hist_path = os.path.join(hist_dir(), "%s_edge_group.jsonl" % stamp)

    moved, failed = [], []
    with open(hist_path, "w", encoding="utf-8") as hf:
        hf.write(json.dumps({
            "_meta": {
                "root": root,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "params": data.get("params", {}),
                "dedup": {k: v for k, v in data.get("dedup", {}).items() if k != "groups"},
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
                hf.write(json.dumps({"src": m["src"], "dst": dst, "group": m["group"]},
                                    ensure_ascii=False) + "\n")
                hf.flush()
            except Exception as exc:
                failed.append({"src": m["src"], "error": str(exc)[:200]})
            if i % 100 == 0:
                log("      已搬运 %d/%d" % (i, len(ready)))

    log("")
    log("[完成] 成功 %d，失败 %d，源缺失 %d" % (len(moved), len(failed), len(missing)))
    for f in failed[:10]:
        log("  [失败] %s -> %s" % (f["src"], f.get("error")))
    log("撤销历史：%s" % hist_path)
    log("如需还原：python %s undo --history \"%s\" --execute"
        % (os.path.basename(__file__), hist_path))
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
            conflict.append(e)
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

    log("[%s] 可还原 %d 项，冲突 %d 项，原文件缺失 %d 项"
        % ("试运行" if not args.execute else "已执行", len(ok), len(conflict), len(notfound)))
    for e in ok[:10]:
        log("  %s  ->  %s" % (e["dst"], e["src"]))
    if len(ok) > 10:
        log("  ...（共 %d 项）" % len(ok))
    for c in conflict[:5]:
        log("  [冲突-跳过] %s" % c.get("src"))
    if not args.execute:
        log("")
        log("加 --execute 真正执行还原。")
    return 0


# ---------------------------------------------------------------- CLI

def _ext_list(text):
    return tuple(e.strip() if e.strip().startswith(".") else "." + e.strip()
                 for e in str(text).split(",") if e.strip())


def build_parser():
    p = argparse.ArgumentParser(
        prog="edge_group.py",
        description="图片内容去重 + 四周边缘分块相似归类：完全相同 -> 重复文件夹；边缘多块一致 -> 同一组。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "常用流程：\n"
            "  dedup  仅看去重情况（只读）\n"
            "  scan -> plan -> apply(--execute)   去重 + 归类 + 搬运\n"
            "  undo --latest --execute            撤销最近一次搬运\n"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dedup", help="只做去重扫描：完全重复清单 + 近重复候选（只读）")
    d.add_argument("dir", help="目标目录")
    d.add_argument("-o", "--output", default="dedup.json", help="输出 JSON 路径，默认 dedup.json")
    d.add_argument("--recursive", action="store_true", help="递归处理子目录")
    d.add_argument("--keep", choices=["top", "first"], default="top",
                   help="重复时保留哪一份：top=目录层级最浅优先(默认)，first=字典序最小")
    d.add_argument("--near-dup", action="store_true", help="额外计算近重复（感知哈希）候选")
    d.add_argument("--near-dist", type=int, default=6, help="近重复判定汉明距离上限，默认 6")
    d.add_argument("--near-limit", type=int, default=500, help="近重复候选输出上限，默认 500")
    d.add_argument("--near-loose", action="store_true",
                   help="放宽：不要求像素尺寸一致（噪声会明显增多）")
    d.add_argument("--preview", type=int, default=30, help="控制台打印的重复组数，默认 30")
    d.add_argument("--ext", default=",".join(IMG_EXT), help="参与处理的扩展名，逗号分隔")
    d.set_defaults(func=cmd_dedup, ext_list=_ext_list)

    s = sub.add_parser("scan", help="去重 + 边缘分块聚类，输出分组结果（只读）")
    s.add_argument("dir", help="目标目录")
    s.add_argument("-o", "--output", default="groups.json", help="分组结果输出路径，默认 groups.json")
    s.add_argument("--recursive", action="store_true", help="递归处理子目录中的图片")
    s.add_argument("--prefix", default="边缘组", help="新建文件夹名前缀，默认「边缘组」")
    s.add_argument("--no-dedup", action="store_true", help="跳过去重，所有图片都进入边缘分类")
    s.add_argument("--keep", choices=["top", "first"], default="top",
                   help="重复时保留哪一份：top=目录层级最浅优先(默认)，first=字典序最小")
    s.add_argument("--near-dup", action="store_true", help="额外输出近重复候选对")
    s.add_argument("--near-dist", type=int, default=6, help="近重复判定汉明距离上限，默认 6")
    s.add_argument("--near-limit", type=int, default=500, help="近重复候选输出上限，默认 500")
    s.add_argument("--near-loose", action="store_true",
                   help="放宽：不要求像素尺寸一致（噪声会明显增多）")
    s.add_argument("--strip", type=float, default=0.10, help="边缘条带厚度占短边比例，默认 0.10")
    s.add_argument("--blocks", type=int, default=8, help="每条边切成几块，默认 8（四边共 32 块）")
    s.add_argument("--block-size", type=int, default=6, help="每块缩略为 NxN 像素，默认 6")
    s.add_argument("--norm-width", type=int, default=600, help="比对前统一缩放到该宽度，默认 600")
    s.add_argument("--eps", type=float, default=0.02, help="块一致判定 RMS 阈值，默认 0.02")
    s.add_argument("--min-match", type=int, default=2, help="同源所需最少一致块数，默认 2")
    s.add_argument("--min-block-std", type=float, default=0.035,
                   help="块内标准差低于此值视为纯色空块，默认 0.035")
    s.add_argument("--ext", default=",".join(IMG_EXT), help="参与处理的扩展名，逗号分隔")
    s.add_argument("--max-images", type=int, default=8000, help="图片张数上限保护，默认 8000")
    s.set_defaults(func=cmd_scan, ext_list=_ext_list)

    q = sub.add_parser("plan", help="查看搬运预览（只读）")
    q.add_argument("groups", help="scan 输出的结果 JSON")
    q.set_defaults(func=cmd_plan)

    a = sub.add_parser("apply", help="执行搬运（默认试运行，加 --execute 才动文件）")
    a.add_argument("groups", help="scan 输出的结果 JSON")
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
    ext_fn = getattr(args, "ext_list", None)
    if ext_fn and getattr(args, "ext", None):
        args.ext = ext_fn(args.ext)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
