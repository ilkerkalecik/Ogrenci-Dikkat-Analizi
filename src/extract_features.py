"""
DAiSEE klipleri (10 sn .avi) → MediaPipe özellik dizisi (.npz cache).

Multi-process: her worker kendi FeatureExtractor'ı ile çalışır.

Kullanım:
    python3 extract_features.py \
        --daisee-root ../data/DAiSEE \
        --out         ../data/features \
        --num-samples 30 \
        --workers     4
"""

from __future__ import annotations
import argparse
import os
import signal
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm


# Worker process'lerinde global olarak tutulan FeatureExtractor (initializer ile kurulur)
_WORKER_EXTRACTOR = None


def _init_worker():
    """Her worker süreç başında bir kere FeatureExtractor kurar."""
    global _WORKER_EXTRACTOR
    # mediapipe TF log gürültüsünü bastır
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel", "3")
    # SIGINT'i ana sürece bırak
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from feature_extractor import FeatureExtractor
    _WORKER_EXTRACTOR = FeatureExtractor(running_mode="image")


def _process_one(args) -> tuple[str, bool, str]:
    """Tek bir video → .npz. Worker tarafında çalışır."""
    video_path, out_file, labels, num_samples = args
    if Path(out_file).exists():
        return (str(out_file), True, "skip")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return (str(out_file), False, "open_failed")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release()
        return (str(out_file), False, "no_frames")

    idxs = np.linspace(0, n - 1, num_samples).astype(int)
    feats = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            feats.append(np.zeros(9, dtype=np.float32))
            continue
        f = _WORKER_EXTRACTOR(frame)
        feats.append(f.to_vector() if f.detected else np.zeros(9, dtype=np.float32))
    cap.release()
    seq = np.stack(feats).astype(np.float32)

    b, e, c, fr = labels
    np.savez_compressed(out_file, x=seq,
                        boredom=int(b), engagement=int(e),
                        confusion=int(c), frustration=int(fr))
    return (str(out_file), True, "ok")


def build_clip_index(daisee_root: Path, split: str) -> dict[str, Path]:
    base = daisee_root / "DataSet" / split
    if not base.exists():
        return {}
    idx: dict[str, Path] = {}
    for ext in (".avi", ".mp4", ".mov"):
        for p in base.rglob(f"*{ext}"):
            idx[p.stem] = p
    return idx


def process_split(daisee_root: Path, split: str, labels_csv: Path,
                  out_dir: Path, num_samples: int, workers: int,
                  max_clips: int | None):
    df = pd.read_csv(labels_csv)
    df.columns = [c.strip() for c in df.columns]
    clip_col = df.columns[0]
    out_split = out_dir / split.lower()
    out_split.mkdir(parents=True, exist_ok=True)

    print(f"[{split}] video indeksi kuruluyor…")
    clip_index = build_clip_index(daisee_root, split)
    print(f"[{split}] {len(clip_index)} video bulundu, {len(df)} etiket var")

    jobs = []
    for _, row in df.iterrows():
        clip_id = str(row[clip_col]).strip()
        stem = clip_id.replace(".avi", "").replace(".mp4", "")
        out_file = out_split / f"{stem}.npz"
        video = clip_index.get(stem)
        if video is None:
            continue
        labels = (row.get("Boredom", 0), row.get("Engagement", 0),
                  row.get("Confusion", 0), row.get("Frustration", 0))
        jobs.append((video, out_file, labels, num_samples))

    if max_clips is not None:
        jobs = jobs[:max_clips]
    print(f"[{split}] işlenecek: {len(jobs)} klip, {workers} worker")

    ok, skip, fail = 0, 0, 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futures = [ex.submit(_process_one, j) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=split):
            _, success, msg = fut.result()
            if msg == "ok":
                ok += 1
            elif msg == "skip":
                skip += 1
            else:
                fail += 1
    print(f"[{split}] kaydedildi: {ok}   atlandı: {skip}   başarısız: {fail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daisee-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("../data/features"))
    ap.add_argument("--num-samples", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--max-clips", type=int, default=None,
                    help="her split için (debug amaçlı) maksimum klip sayısı")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    labels_dir = args.daisee_root / "Labels"

    for split, csv_name in [
        ("Train",      "TrainLabels.csv"),
        ("Validation", "ValidationLabels.csv"),
        ("Test",       "TestLabels.csv"),
    ]:
        csv_path = labels_dir / csv_name
        if not csv_path.exists():
            print(f"⚠ atlanıyor — bulunamadı: {csv_path}")
            continue
        process_split(args.daisee_root, split, csv_path,
                      args.out, args.num_samples, args.workers, args.max_clips)


if __name__ == "__main__":
    main()
