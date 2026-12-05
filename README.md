# Fast Video Montage Builder

A fast, optional GPU-accelerated Python CLI tool (`cat_montage_fast.py`) that scans a folder of video clips for peak motion and stitches the most active segments into a compact H.265 MP4 montage.

## How It Works

1. Scans `input_dir` for supported video files (`.mp4`, `.mkv`, `.mov`, `.avi`, `.ts`).
2. Performs a fast keyframe-only motion scan (`-skip_frame nokey`) by piping `160x90` grayscale frames at 2 FPS from `ffmpeg` into `numpy`—avoiding full-frame decoding.
3. Scores each sampled frame by combining:
   - Deviation from the clip's average frame (background difference)
   - Frame-to-frame difference
4. Uses a sliding window to find the peak-action interval of `--clip-seconds` in each video, skipping clips below `--min-motion`.
5. Scales, pads, and encodes kept segments in parallel (`ThreadPoolExecutor`) with `ffmpeg` into a temporary directory:
   - **CPU (`libx265`)** by default
   - **NVIDIA GPU (`hevc_nvenc` + CUDA `-hwaccel cuda`)** with `--nvenc` (automatically capped at 3 concurrent workers to avoid NVENC session limits)
6. Concatenates all kept segments with `-c copy` and `-movflags +faststart` into `output_file`.

## Requirements

- Python 3.10+
- [`ffmpeg`](https://ffmpeg.org/) available on `PATH` (with CUDA/NVENC support if using `--nvenc`)
- `numpy`

Install Python dependency:

```bash
pip install numpy
```

## Usage

```bash
python cat_montage_fast.py <input_dir> <output_file> [options]
```

```bash
python cat_montage_fast.py ".\vids" ".\cat_highlights.mp4" --nvenc --captions --music ".\sneaky_snitch.mp3"
```

### Examples

CPU encoding:

```bash
python cat_montage_fast.py ./vids montage.mp4
```

NVIDIA GPU-accelerated encoding:

```bash
python cat_montage_fast.py ./vids montage.mp4 --nvenc --clip-seconds 5 --min-motion 2.0
```

### Options

| Argument | Default | Description |
| --- | --- | --- |
| `input_dir` | — | Folder containing source videos |
| `output_file` | — | Output MP4 path |
| `--clip-seconds` | `4.0` | Seconds to keep per clip |
| `--min-motion` | `1.5` | Minimum motion score to keep a clip |
| `--width` | `1920` | Output video width |
| `--height` | `1080` | Output video height |
| `--fps` | `30` | Output frame rate |
| `--crf` | `26` | Quality factor (`-crf` for `libx265`, `-cq` for `hevc_nvenc`) |
| `--nvenc` | `false` | Use CUDA hardware decoding and `hevc_nvenc` encoding (caps workers at 3) |
| `--workers` | `4` | Number of parallel worker threads |

## License

See [LICENSE](LICENSE).
