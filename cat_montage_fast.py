#!/usr/bin/env python3
import argparse
import os
import random
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".ts"}
SCAN_W, SCAN_H, SCAN_FPS = 160, 90, 2

CAPTIONS_CHILL = [
    "Activating stealth mode...",
    "Suspiciously quiet...",
    "Plotting world domination",
    "Inspecting the perimeter",
    "Zero thoughts. Just vibes.",
    "Definitely not up to anything",
    "Target acquired...",
    "Neighborhood watch on duty",
]

CAPTIONS_CHAOS = [
    "ENGAGING ZOOMIES",
    "Parkour! Parkour!",
    "3 AM energy detected",
    "Maximum chaos achieved",
    "Physics has left the chat",
    "Turboboost activated",
    "Who let the goblin out?",
    "Breaking the sound barrier",
]


def find_default_font() -> Path | None:
    candidates = [
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def find_peak_action_window(video_path: Path, clip_seconds: float) -> tuple[float, float, float]:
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


def pick_caption(score: float, chaos_threshold: float, idx: int) -> str:
    rng = random.Random(idx * 31 + int(score * 100))
    pool = CAPTIONS_CHAOS if score >= chaos_threshold else CAPTIONS_CHILL
    return rng.choice(pool)


def process_single_video(args: tuple) -> tuple[int, Path | None, float, str]:
    (
        idx, video, tmp_dir, clip_seconds, min_motion, chaos_threshold,
        width, height, fps, crf, use_nvenc, enable_captions, font_path,
    ) = args

    start_sec, actual_len, score = find_peak_action_window(video, clip_seconds)
    if actual_len <= 0 or score < min_motion:
        return idx, None, 0.0, f"SKIP  {video.name} (motion={score:.2f} < {min_motion})"

    seg_path = Path(tmp_dir) / f"seg_{idx:04d}.mp4"
    vf_parts = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        f"fps={fps}",
    ]

    caption_note = ""
    if enable_captions:
        caption = pick_caption(score, chaos_threshold, idx)
        caption_note = f' | "{caption}"'
        font_opt = ""
        if font_path is not None:
            escaped_font = font_path.as_posix().replace(":", r"\:")
            font_opt = f"fontfile='{escaped_font}':"

        fontsize = max(24, height // 24)
        drawtext = (
            f"drawtext={font_opt}"
            f"text='{escape_drawtext(caption)}':"
            f"fontcolor=white:fontsize={fontsize}:"
            f"box=1:boxcolor=black@0.55:boxborderw=14:"
            f"x=(w-text_w)/2:y=h-text_h-{height // 18}"
        )
        vf_parts.append(drawtext)

    vf_parts.append("format=yuv420p")
    vf = ",".join(vf_parts)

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
        return idx, None, 0.0, f"FAIL  {video.name} -> {err}"

    return idx, seg_path, actual_len, f"KEEP  {video.name} @ {start_sec:5.1f}s (motion={score:.2f}){caption_note}"


def add_background_music(
    video_in: Path,
    music_path: Path,
    output_file: Path,
    total_duration: float,
    music_volume: float,
    keep_cam_audio: bool,
) -> None:
    fade_len = min(2.0, total_duration / 3)
    fade_start = max(0.0, total_duration - fade_len)

    if keep_cam_audio:
        filter_complex = (
            f"[0:a]volume=0.35[cam];"
            f"[1:a]volume={music_volume},afade=t=out:st={fade_start:.2f}:d={fade_len:.2f}[bg];"
            f"[cam][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
    else:
        filter_complex = (
            f"[1:a]volume={music_volume},afade=t=out:st={fade_start:.2f}:d={fade_len:.2f}[aout]"
        )

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video_in),
        "-stream_loop", "-1", "-i", str(music_path),
        "-filter_complex", filter_complex,
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        str(output_file),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"Adding music failed (originals were NOT modified):\n{proc.stderr}")


def cleanup_originals(videos: list[Path], move_dir: Path | None, delete: bool) -> None:
    if move_dir is not None:
        move_dir.mkdir(parents=True, exist_ok=True)
        for video in videos:
            shutil.move(str(video), str(move_dir / video.name))
        print(f"Moved {len(videos)} original files to {move_dir}")
    elif delete:
        for video in videos:
            video.unlink()
        print(f"Deleted {len(videos)} original files.")


def build_montage(args: argparse.Namespace) -> None:
    videos = sorted(
        p for p in args.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        raise SystemExit(f"No video files found in {args.input_dir}")

    if args.music and not args.music.exists():
        raise SystemExit(f"Music file not found: {args.music}")

    font_path = args.font or find_default_font()
    if args.captions and font_path is None:
        print("Warning: No default font found; pass --font if captions fail to render.")

    workers = min(args.workers, 3) if args.nvenc else args.workers
    print(f"Processing {len(videos)} videos with {workers} workers (NVENC={args.nvenc})...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tasks = [
            (
                idx, video, tmp_dir,
                args.clip_seconds, args.min_motion, args.chaos_threshold,
                args.width, args.height, args.fps,
                args.crf, args.nvenc, args.captions, font_path,
            )
            for idx, video in enumerate(videos)
        ]

        results: dict[int, tuple[Path, float]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_single_video, t) for t in tasks]
            for fut in as_completed(futures):
                idx, seg_path, seg_len, msg = fut.result()
                print(msg)
                if seg_path is not None:
                    results[idx] = (seg_path, seg_len)

        if not results:
            raise SystemExit("No clips kept. Originals were NOT modified.")

        concat_list = Path(tmp_dir) / "concat.txt"
        total_duration = 0.0
        with concat_list.open("w", encoding="utf-8") as f:
            for idx in sorted(results):
                seg_path, seg_len = results[idx]
                total_duration += seg_len
                f.write(f"file '{seg_path.as_posix()}'\n")

        concat_target = Path(tmp_dir) / "montage_raw.mp4" if args.music else args.output_file
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_list),
                "-c", "copy",
                "-movflags", "+faststart",
                str(concat_target),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise SystemExit(f"Concat failed (originals were NOT modified):\n{proc.stderr}")

        if args.music:
            print(f"Adding background music ({args.music.name})...")
            add_background_music(
                concat_target,
                args.music,
                args.output_file,
                total_duration,
                args.music_volume,
                args.keep_cam_audio,
            )

    if not args.output_file.exists() or args.output_file.stat().st_size == 0:
        raise SystemExit("Output file is missing or empty. Originals were NOT modified.")

    size_mb = args.output_file.stat().st_size / (1024 * 1024)
    print(f"\nDone: {args.output_file} ({len(results)}/{len(videos)} clips kept, {size_mb:.1f} MB)")

    if args.move_originals or args.delete_originals:
        cleanup_originals(videos, args.move_originals, args.delete_originals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fast GPU-accelerated cat montage builder.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--clip-seconds", type=float, default=4.0)
    parser.add_argument("--min-motion", type=float, default=1.5)
    parser.add_argument("--chaos-threshold", type=float, default=4.0, help="Motion score above which 'chaos' captions are used.")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--crf", type=int, default=26)
    parser.add_argument("--nvenc", action="store_true")
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--captions", action="store_true", help="Overlay funny motion-matched captions on each clip.")
    parser.add_argument("--font", type=Path, default=None, help="Optional path to a .ttf font file for captions.")
    parser.add_argument("--music", type=Path, default=None, help="Path to a royalty-free .mp3/.wav background track.")
    parser.add_argument("--music-volume", type=float, default=0.5, help="Background music volume (default: 0.5).")
    parser.add_argument("--keep-cam-audio", action="store_true", help="Mix original camera audio with the music instead of replacing it.")

    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--move-originals", type=Path, default=None)
    cleanup.add_argument("--delete-originals", action="store_true")

    build_montage(parser.parse_args())