#!/usr/bin/env python3
import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".ts"}
SCAN_W, SCAN_H, SCAN_FPS = 160, 90, 2


def find_peak_action_window(video_path: Path, clip_seconds: float) -> tuple[float, float, float]:
    """
    Fast keyframe-only motion scan via FFmpeg -> NumPy.
    Skips ~95% of decoding work while still finding peak cat activity.
    """
    cmd = [
        "ffmpeg", "-v", "error",
        "-skip_frame", "nokey",
        "-i", str(video_path),
        "-vf", f"fps={SCAN_FPS},scale={SCAN_W}:{SCAN_H},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return 0.0, 0.0, 0.0

    frame_bytes = SCAN_W * SCAN_H
    num_frames = len(proc.stdout) // frame_bytes
    if num_frames < 2:
        return 0.0, 0.0, 0.0

    stack = np.frombuffer(proc.stdout[: num_frames * frame_bytes], dtype=np.uint8)
    stack = stack.reshape((num_frames, SCAN_H, SCAN_W)).astype(np.float32)

    mean_frame = np.mean(stack, axis=0)
    bg_diff = np.mean(np.abs(stack - mean_frame), axis=(1, 2))

    frame_diff = np.zeros(num_frames, dtype=np.float32)
    frame_diff[1:] = np.mean(np.abs(stack[1:] - stack[:-1]), axis=(1, 2))

    scores = 0.5 * bg_diff + 0.5 * frame_diff

    duration = num_frames / SCAN_FPS
    actual_len = min(clip_seconds, duration)
    win_samples = max(1, int(round(actual_len * SCAN_FPS)))

    if len(scores) <= win_samples:
        return 0.0, actual_len, float(np.mean(scores))

    kernel = np.ones(win_samples, dtype=np.float32) / win_samples
    window_means = np.convolve(scores, kernel, mode="valid")
    best_idx = int(np.argmax(window_means))

    return best_idx / SCAN_FPS, actual_len, float(window_means[best_idx])


def process_single_video(args: tuple) -> tuple[int, Path | None, str]:
    idx, video, tmp_dir, clip_seconds, min_motion, width, height, fps, crf, use_nvenc = args

    start_sec, actual_len, score = find_peak_action_window(video, clip_seconds)
    if actual_len <= 0 or score < min_motion:
        return idx, None, f"SKIP  {video.name} (motion={score:.2f} < {min_motion})"

    seg_path = Path(tmp_dir) / f"seg_{idx:04d}.mp4"
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p"
    )

    if use_nvenc:
        hw_in = ["-hwaccel", "cuda"]
        vcodec = ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
    else:
        hw_in = []
        vcodec = ["-c:v", "libx265", "-preset", "fast", "-crf", str(crf)]

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        *hw_in,
        "-ss", f"{start_sec:.3f}",
        "-i", str(video),
        "-t", f"{actual_len:.3f}",
        "-map", "0:v:0", "-map", "0:a?",
        "-vf", vf,
        *vcodec,
        "-tag:v", "hvc1",
        "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
        str(seg_path),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "unknown error"
        return idx, None, f"FAIL  {video.name} -> {err}"

    return idx, seg_path, f"KEEP  {video.name} @ {start_sec:5.1f}s (motion={score:.2f})"


def build_montage(args: argparse.Namespace) -> None:
    videos = sorted(
        p for p in args.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        raise SystemExit(f"No video files found in {args.input_dir}")

    # Cap concurrent sessions for NVENC so NVIDIA drivers don't reject jobs
    workers = min(args.workers, 3) if args.nvenc else args.workers
    print(f"Processing {len(videos)} videos with {workers} workers (NVENC={args.nvenc})...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tasks = [
            (
                idx, video, tmp_dir,
                args.clip_seconds, args.min_motion,
                args.width, args.height, args.fps,
                args.crf, args.nvenc,
            )
            for idx, video in enumerate(videos)
        ]

        results: dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_single_video, t) for t in tasks]
            for fut in as_completed(futures):
                idx, seg_path, msg = fut.result()
                print(msg)
                if seg_path is not None:
                    results[idx] = seg_path

        if not results:
            raise SystemExit("No clips kept. Check FAIL messages above or lower --min-motion.")

        concat_list = Path(tmp_dir) / "concat.txt"
        with concat_list.open("w", encoding="utf-8") as f:
            for idx in sorted(results):
                f.write(f"file '{results[idx].as_posix()}'\n")

        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_list),
                "-c", "copy",
                "-movflags", "+faststart",
                str(args.output_file),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise SystemExit(f"Concat failed:\n{proc.stderr}")

    size_mb = args.output_file.stat().st_size / (1024 * 1024)
    print(f"\nDone: {args.output_file} ({len(results)}/{len(videos)} clips kept, {size_mb:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fast GPU-accelerated motion montage builder.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--clip-seconds", type=float, default=4.0)
    parser.add_argument("--min-motion", type=float, default=1.5)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--crf", type=int, default=26)
    parser.add_argument("--nvenc", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    build_montage(parser.parse_args())