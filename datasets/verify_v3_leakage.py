#!/usr/bin/env python3
"""Zero-leakage verifier across v3 training pools, v2/v3 benchmarks, v3 validation, and calibration sets.

Checks (using pure cv2 + numpy + hashlib):
  1. Canonical path disjointness across {v3_train, v2_bench, v3_bench, v3_val, calib}.
  2. Forbidden test/val scene & game substring check on all v3 training paths.
  3. Exact SHA-256 file digest deduplication.
  4. Vectorized 64-bit dHash & 64-bit DCT pHash Hamming distance check (threshold <= 6).
  5. Optional SuperScale source_id exclusion verification (holding out `grip`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import cv2
import numpy as np

REPO_ROOT = _REPO

FORBIDDEN_TRAIN_SUBSTRINGS = [
    "prey",
    "nfs_payback",
    "nfs payback",
    "ghostwire_tokyo",
    "dynamic_town05",
    "dynamic_town07",
    "static_town05",
    "realisticrendering",
    "ascteuthisan",
    "suntemple",
    "test-hr",
    "validation-hr",
    "/test_v3/",
    "\\test_v3\\",
    "test_biome",
    "test_seq",
    "val_biome",
    "val_seq",
    "v3_unseen_pack",
    "unseen_bench_720p",
    "val_720p_v3",
    "originals/hr/grip",
    "originals\\hr\\grip",
]

_POPCOUNT_U16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def resolve_cross_os_path(path: str | Path) -> str:
    s = str(path)
    if os.name == "nt":
        if s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
            return f"{s[5].upper()}:{s[6:]}"
    else:
        if len(s) >= 3 and s[1:3] in (":/", ":\\"):
            drive = s[0].lower()
            rest = s[2:].replace("\\", "/")
            return f"/mnt/{drive}{rest}"
    return s


def canonical_path(path: str | Path) -> str:
    r = resolve_cross_os_path(path)
    try:
        return str(Path(r).resolve()).replace("\\", "/").lower()
    except OSError:
        return str(Path(r)).replace("\\", "/").lower()


def compute_hashes_from_gray(gray: np.ndarray) -> Tuple[int, int, float]:
    std = float(np.std(gray))
    g9 = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits_d = (g9[:, 1:] > g9[:, :-1]).reshape(-1)
    dhash = int(np.packbits(bits_d, bitorder="big").view(np.uint64)[0])

    g32 = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(g32)[:8, :8]
    flat = dct.reshape(-1)
    med = float(np.median(flat[1:]))
    bits_p = flat > med
    phash = int(np.packbits(bits_p, bitorder="big").view(np.uint64)[0])
    return dhash, phash, std


def _hash_file_record(path_str: str) -> Optional[dict]:
    rpath = resolve_cross_os_path(path_str)
    p = Path(rpath)
    if not p.exists():
        return None
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    arr = np.frombuffer(raw, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    dh, ph, std = compute_hashes_from_gray(gray)
    return {
        "label": str(path_str),
        "canon": canonical_path(p),
        "sha256": sha,
        "dhash": dh,
        "phash": ph,
        "std": std,
    }


def _hash_blob_record(item: Tuple[str, bytes]) -> Optional[dict]:
    label, raw = item
    sha = hashlib.sha256(raw).hexdigest()
    arr = np.frombuffer(raw, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    dh, ph, std = compute_hashes_from_gray(gray)
    return {
        "label": label,
        "canon": label.lower(),
        "sha256": sha,
        "dhash": dh,
        "phash": ph,
        "std": std,
    }


def hash_paths(paths: Sequence[str], workers: int = 8) -> List[dict]:
    uniq = sorted({resolve_cross_os_path(p) for p in paths})
    if not uniq:
        return []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(_hash_file_record, uniq))
    return [r for r in recs if r is not None]


def hash_blobs(blobs: Sequence[Tuple[str, bytes]], workers: int = 8) -> List[dict]:
    if not blobs:
        return []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(_hash_blob_record, blobs))
    return [r for r in recs if r is not None]


def vectorized_hamming_matches(
    recs_a: Sequence[dict],
    recs_b: Sequence[dict],
    max_dist: int = 6,
    min_std: float = 2.0,
) -> List[dict]:
    if not recs_a or not recs_b:
        return []
    a_filt = [r for r in recs_a if r["std"] >= min_std]
    b_filt = [r for r in recs_b if r["std"] >= min_std]
    if not a_filt or not b_filt:
        return []

    dh_a = np.array([r["dhash"] for r in a_filt], dtype=np.uint64)
    dh_b = np.array([r["dhash"] for r in b_filt], dtype=np.uint64)
    ph_a = np.array([r["phash"] for r in a_filt], dtype=np.uint64)
    ph_b = np.array([r["phash"] for r in b_filt], dtype=np.uint64)

    hits: List[dict] = []
    chunk = 512
    for s in range(0, len(a_filt), chunk):
        e = min(len(a_filt), s + chunk)
        xor_d = dh_a[s:e, None] ^ dh_b[None, :]
        dist_d = (
            _POPCOUNT_U16[xor_d & 0xFFFF].astype(np.uint16)
            + _POPCOUNT_U16[(xor_d >> 16) & 0xFFFF]
            + _POPCOUNT_U16[(xor_d >> 32) & 0xFFFF]
            + _POPCOUNT_U16[(xor_d >> 48) & 0xFFFF]
        )
        xor_p = ph_a[s:e, None] ^ ph_b[None, :]
        dist_p = (
            _POPCOUNT_U16[xor_p & 0xFFFF].astype(np.uint16)
            + _POPCOUNT_U16[(xor_p >> 16) & 0xFFFF]
            + _POPCOUNT_U16[(xor_p >> 32) & 0xFFFF]
            + _POPCOUNT_U16[(xor_p >> 48) & 0xFFFF]
        )
        mask = (dist_d <= max_dist) & (dist_p <= max_dist)
        if np.any(mask):
            ii, jj = np.where(mask)
            for r_i, c_j in zip(ii.tolist(), jj.tolist()):
                hits.append({
                    "a": a_filt[s + r_i]["label"],
                    "b": b_filt[c_j]["label"],
                    "dhash_dist": int(dist_d[r_i, c_j]),
                    "phash_dist": int(dist_p[r_i, c_j]),
                })
                if len(hits) >= 50:
                    return hits
    return hits


def extract_manifest_paths(manifest_path: Path) -> List[str]:
    if not manifest_path.exists():
        return []
    data = json.loads(manifest_path.read_text())
    paths: List[str] = []
    if "categories" in data:
        for items in data["categories"].values():
            for it in items:
                for k in ("hr_1080p", "lr_720p"):
                    if k in it and it[k]:
                        paths.append(it[k])
    if "temporal_sequences" in data:
        for tp in data["temporal_sequences"]:
            for k in ("hr0", "hr1", "lr0", "lr1"):
                if k in tp and tp[k]:
                    paths.append(tp[k])
    if "splits" in data:
        for items in data["splits"].values():
            for it in items:
                for k in ("hr_1080p", "lr_720p", "lr_540p", "lr_900p"):
                    if k in it and it[k]:
                        paths.append(it[k])
    if "items" in data:
        for it in data["items"]:
            for k in ("lr_720p", "hr_1080p"):
                if k in it and it[k]:
                    paths.append(it[k])
    return sorted(set(paths))


def discover_v3_train_paths(repo_root: Path = REPO_ROOT) -> Tuple[List[str], Set[int]]:
    """Collect all file-based v3 training paths and excluded SuperScale grip source_ids."""
    raw_v2 = repo_root / "datasets" / "raw_v2"
    manifests_v1 = repo_root / "datasets" / "manifests"
    manifests_v3 = repo_root / "datasets" / "manifests_v3"

    # Prefer explicit manifest if generated by build_v3_cache_and_manifests.py
    tr_manifest = manifests_v3 / "v3_train_sources.json"
    if tr_manifest.exists():
        jm = json.loads(tr_manifest.read_text())
        return jm.get("paths", []), set(jm.get("excluded_superscale_sids", []))

    paths: List[str] = []
    exts = {".png", ".jpg", ".jpeg", ".webp"}

    kim_train_games = [
        "The_Ascent", "RE4", "Hardspace_Shipbreaker", "The_Outer_Worlds",
        "SOTTR", "Metro_Exodus", "Dead_Space_2023", "BF1", "Dying_Light_2",
    ]
    for g in kim_train_games:
        gd = raw_v2 / "kim_8k_aaa" / g
        if gd.exists():
            paths.extend(str(p) for p in sorted(gd.rglob("*")) if p.is_file() and p.suffix.lower() in exts)

    ss_orig = raw_v2 / "kim_superscale" / "originals" / "hr"
    for g in ("the_witcher_3", "shadow_of_the_tomb_raider"):
        gd = ss_orig / g
        if gd.exists():
            paths.extend(str(p) for p in sorted(gd.rglob("*")) if p.is_file() and p.suffix.lower() in exts)

    gi_tr = raw_v2 / "gameir_sr" / "train"
    if gi_tr.exists():
        paths.extend(
            str(p) for p in sorted(gi_tr.rglob("*.png"))
            if p.is_file() and "town07" not in p.name.lower()
        )

    srgd_p = manifests_v1 / "srgd_manifest.json"
    if srgd_p.exists():
        srgd = json.loads(srgd_p.read_text())
        paths.extend(e["hr_1080p"] for e in srgd["splits"]["train"])

    rpg_p = manifests_v1 / "rpg2d_manifest.json"
    if rpg_p.exists():
        rpg = json.loads(rpg_p.read_text())
        for e in rpg["splits"]["train"]:
            paths.append(e["hr_1080p"])
            paths.append(e["lr_720p"])

    return sorted(set(paths)), set()


def _compare_pair(
    name_a: str,
    recs_a: Sequence[dict],
    name_b: str,
    recs_b: Sequence[dict],
    max_dist: int = 6,
    check_perceptual: bool = True,
) -> dict:
    can_a = {r["canon"]: r["label"] for r in recs_a}
    can_b = {r["canon"]: r["label"] for r in recs_b}
    path_overlap = sorted(set(can_a) & set(can_b))

    sha_a: Dict[str, str] = {}
    for r in recs_a:
        sha_a.setdefault(r["sha256"], r["label"])
    sha_b: Dict[str, str] = {}
    for r in recs_b:
        sha_b.setdefault(r["sha256"], r["label"])
    common_sha = sorted(set(sha_a) & set(sha_b))
    sha_overlap = [{"a": sha_a[h], "b": sha_b[h], "sha256": h} for h in common_sha[:25]]

    hash_hits = vectorized_hamming_matches(recs_a, recs_b, max_dist=max_dist) if check_perceptual else []

    return {
        "pair": f"{name_a}_vs_{name_b}",
        "count_a": len(recs_a),
        "count_b": len(recs_b),
        "path_overlap_count": len(path_overlap),
        "path_overlaps": path_overlap[:25],
        "sha256_overlap_count": len(common_sha),
        "sha256_overlaps": sha_overlap,
        "perceptual_overlap_count": len(hash_hits) if check_perceptual else 0,
        "perceptual_overlaps": hash_hits[:25],
    }


def run_leakage_audit(
    repo_root: Path = REPO_ROOT,
    max_dist: int = 6,
    include_parquet_blobs: bool = True,
    out_path: Optional[Path] = None,
    parquet_recs_path: Optional[Path] = None,
) -> dict:
    mv2 = repo_root / "datasets" / "manifests_v2"
    mv3 = repo_root / "datasets" / "manifests_v3"

    v2_bench_paths = extract_manifest_paths(mv2 / "benchmark_720p_large.json")
    v3_bench_paths = extract_manifest_paths(mv3 / "benchmark_720p_v3_diverse.json")
    v3_val_paths = extract_manifest_paths(mv3 / "val_diverse_v3.json")
    calib_paths = extract_manifest_paths(mv2 / "calib_720p_diverse.json")
    v3_train_paths, excl_ss_sids = discover_v3_train_paths(repo_root)

    # 1. Forbidden substring check on v3 train paths
    forbidden_hits: List[dict] = []
    for p in v3_train_paths:
        pl = canonical_path(p)
        for sub in FORBIDDEN_TRAIN_SUBSTRINGS:
            if sub in pl:
                forbidden_hits.append({"path": p, "forbidden": sub})
                break

    # 2. Hash all split image sets
    recs_v2_bench = hash_paths(v2_bench_paths)
    recs_v3_bench = hash_paths(v3_bench_paths)
    recs_v3_val = hash_paths(v3_val_paths)
    recs_calib = hash_paths(calib_paths)
    recs_v3_train = hash_paths(v3_train_paths)

    if include_parquet_blobs:
        if parquet_recs_path is not None and Path(parquet_recs_path).exists():
            pq_recs = json.loads(Path(parquet_recs_path).read_text())
            if excl_ss_sids:
                pq_recs = [
                    r for r in pq_recs
                    if not (r["label"].startswith("superscale/") and any(f"#sid{s}_" in r["label"] for s in excl_ss_sids))
                ]
            recs_v3_train.extend(pq_recs)
        else:
            try:
                import pyarrow.parquet as pq
                raw_v2 = repo_root / "datasets" / "raw_v2"
                lsdir_pqs = sorted((raw_v2 / "lsdir_natural" / "data").glob("*.parquet"))
                blobs: List[Tuple[str, bytes]] = []
                for pq_p in lsdir_pqs:
                    tbl = pq.read_table(pq_p, columns=["image"])
                    for idx, item in enumerate(tbl["image"].to_pylist()):
                        b = item.get("bytes") if isinstance(item, dict) else item
                        if b:
                            blobs.append((f"lsdir/{pq_p.name}#{idx}", bytes(b)))

                ss_pqs = sorted((raw_v2 / "kim_superscale" / "data").glob("*.parquet"))[:5]
                for pq_p in ss_pqs:
                    tbl = pq.read_table(pq_p, columns=["hr", "source_id"])
                    hrs = tbl["hr"].to_pylist()
                    sids = tbl["source_id"].to_pylist()
                    for idx, (item, sid) in enumerate(zip(hrs, sids)):
                        if int(sid) in excl_ss_sids:
                            continue
                        b = item.get("bytes") if isinstance(item, dict) else item
                        if b:
                            blobs.append((f"superscale/{pq_p.name}#sid{sid}_{idx}", bytes(b)))
                recs_v3_train.extend(hash_blobs(blobs))
            except ImportError:
                pass

    comparisons = [
        _compare_pair("v3_train", recs_v3_train, "v2_bench", recs_v2_bench, max_dist=max_dist),
        _compare_pair("v3_train", recs_v3_train, "v3_bench", recs_v3_bench, max_dist=max_dist),
        _compare_pair("v3_train", recs_v3_train, "v3_val", recs_v3_val, max_dist=max_dist),
        # calib_720p_diverse.json is built from train sources, so check path/sha vs train & full check vs all eval/val
        _compare_pair("v3_train", recs_v3_train, "calib", recs_calib, max_dist=max_dist, check_perceptual=False),
        _compare_pair("calib", recs_calib, "v2_bench", recs_v2_bench, max_dist=max_dist),
        _compare_pair("calib", recs_calib, "v3_bench", recs_v3_bench, max_dist=max_dist),
        _compare_pair("calib", recs_calib, "v3_val", recs_v3_val, max_dist=max_dist),
        _compare_pair("v3_bench", recs_v3_bench, "v3_val", recs_v3_val, max_dist=max_dist),
        _compare_pair("v2_bench", recs_v2_bench, "v3_bench", recs_v3_bench, max_dist=max_dist),
        _compare_pair("v2_bench", recs_v2_bench, "v3_val", recs_v3_val, max_dist=max_dist),
    ]

    total_overlaps = len(forbidden_hits) + sum(
        c["path_overlap_count"] + c["sha256_overlap_count"] + c["perceptual_overlap_count"]
        for c in comparisons
    )

    audit = {
        "status": "PASS" if total_overlaps == 0 else "FAIL",
        "max_hamming_dist_threshold": max_dist,
        "total_overlaps": total_overlaps,
        "counts": {
            "v3_train": len(recs_v3_train),
            "v2_bench": len(recs_v2_bench),
            "v3_bench": len(recs_v3_bench),
            "v3_val": len(recs_v3_val),
            "calib": len(recs_calib),
        },
        "excluded_superscale_grip_sids": sorted(excl_ss_sids),
        "forbidden_train_substring_hits": forbidden_hits[:25],
        "comparisons": comparisons,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-dist", type=int, default=6)
    parser.add_argument("--no-parquet", action="store_true")
    parser.add_argument("--parquet-recs", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "datasets" / "manifests_v3" / "v3_leakage_audit.json",
    )
    args = parser.parse_args()

    audit = run_leakage_audit(
        repo_root=REPO_ROOT,
        max_dist=args.max_dist,
        include_parquet_blobs=not args.no_parquet,
        out_path=args.out,
        parquet_recs_path=args.parquet_recs,
    )
    print(json.dumps({
        "status": audit["status"],
        "total_overlaps": audit["total_overlaps"],
        "counts": audit["counts"],
        "out": str(args.out),
    }, indent=2), flush=True)
    if audit["total_overlaps"] != 0:
        for c in audit["comparisons"]:
            if c["path_overlap_count"] or c["sha256_overlap_count"] or c["perceptual_overlap_count"]:
                print("[OVERLAP]", json.dumps(c, indent=2), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
