"""Noise-type-aware denoising for short videos (extension of the dashboard, SO5).

Every frame goes through the same detection as a photo (src/hybrid.py), measured on the brightness
channel because video codecs store colour at reduced resolution. The decisions are smoothed
over time (majority of 5 neighbouring frames) so that a single misdetected frame does not flicker,
then every frame is cleaned with the method chosen for its noise type. Frames without visible noise
are kept unchanged.

For testing, known noise can be added to a part of a clean video before it is checked (TestNoise); the
summary then also reports how many frames were labelled correctly and the PSNR before and after cleaning.

The example videos in assets/videos are real camera footage: the test sequences "stefan" (tennis) and "foreman"
from the Xiph.org Video Test Media collection (https://media.xiph.org/video/derf/), converted to H.264.

Usage:
    python -m src.video --demo demo.mp4     # demo: the tennis clip with salt & pepper from 1.0 s to 8.5 s
    python -m src.video demo.mp4            # writes demo_<n>_clean.mp4 and demo_<n>_compare.mp4
    python -m src.video assets/videos/foreman.mp4 --add sp 0.10 --part 0.2 0.8   # test: noise in 20-80 % of the video
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.hybrid import apply_method, choose_method, detect, to_float
from src.metrics import psnr
from src.noise import add_noise
from src.periodic import add_periodic

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "videos"   # stefan.mp4 and foreman.mp4 (Xiph.org)
MAX_SIDE = 640      # longer frames are reduced (nearest neighbour keeps the noise statistics)
MAX_SECONDS = 20
SMOOTH = 5          # frames in the majority vote
# Video-only rule for coarse, changing grain (e.g. a "noise" effect or a dark phone video, then H.264/HEVC):
# compression smears such grain over 3-5 pixels, so the per-pixel noise floor misses it, but the grain changes
# from frame to frame while texture moves with the scene. Measured on consecutive frames at half size after
# global alignment; set between clean clips (at most 2.5) and a noisy CapCut export (at least 6.9).
GRAIN_MIN = 4.5
GRAIN_VOTE = 15    # frames in the majority vote for grain
COLORS = {"sp": (42, 120, 214), "gaussian": (27, 175, 122), "speckle": (235, 104, 52), "periodic": (123, 97, 209),
          "none": (124, 133, 149)}
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"  # has Turkish letters
LABELS_EN = {"noisy": "Noisy input", "clean": "Cleaned",
             "noise": {"sp": "Salt & pepper", "gaussian": "Gaussian", "speckle": "Speckle", "periodic": "Periodic",
                       "none": "No visible noise"},
             "methods": {"adaptive_median": "adaptive median", "median": "median", "dncnn_sigma": "DnCNN-σ",
                         "temporal_nlm": "temporal NLM",
                         "dncnn_blind": "DnCNN-B", "notch": "notch filter"}}


def read_frames(path, max_side=MAX_SIDE, max_seconds=MAX_SECONDS):
    """RGB uint8 frames (even width and height, as H.264 needs) and the frame rate."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("the video could not be opened")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    frames = []
    while len(frames) < int(max_seconds * fps):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        if size != (w, h):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_NEAREST)
        frames.append(np.ascontiguousarray(frame[..., ::-1]))
    cap.release()
    if not frames:
        raise ValueError("the video has no frames")
    return frames, fps


def temporal_noise(prev, cur, block=8):
    """Noise that changes between two frames (0-255 scale): robust std of their difference at half size, after
    aligning the global camera shift, in the quietest 10 % of 8x8 blocks (moving texture lands in other blocks)."""
    def half(frame):
        g = to_float(frame)
        g = g.mean(axis=2) if g.ndim == 3 else g
        return cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
    a, b = half(prev), half(cur)
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    a = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REFLECT)
    d = (b - a) * 255
    m = 8  # skip the border that the shift brings in
    d, b = d[m:-m, m:-m], b[m:-m, m:-m]
    h, w = d.shape[0] // block * block, d.shape[1] // block * block

    def blocks(x):
        return x[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2).reshape(-1, block * block)

    db, mean = blocks(d), blocks(b).mean(axis=1)
    std = np.median(np.abs(db - np.median(db, axis=1, keepdims=True)), axis=1) / 0.6745
    mid = (mean > 0.15) & (mean < 0.92)
    return float(np.percentile(std[mid] if mid.sum() > 20 else std, 10)) / np.sqrt(2)


def temporal_nlm(frames, i, level):
    """Clean frame i of coarse, changing grain with non-local means over three neighbouring frames at half size."""
    h, w = frames[i].shape[:2]
    idx = [max(i - 1, 0), i, min(i + 1, len(frames) - 1)]
    small = [np.ascontiguousarray(cv2.resize(frames[j], (w // 2, h // 2), interpolation=cv2.INTER_AREA)) for j in idx]
    strength = float(np.clip(level, 3, 20))
    if small[0].ndim == 3:
        out = cv2.fastNlMeansDenoisingColoredMulti(small, 1, 3, None, strength, strength, 5, 11)
    else:
        out = cv2.fastNlMeansDenoisingMulti(small, 1, 3, None, [strength], 5, 11)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def smooth(labels, k=SMOOTH):
    half = k // 2
    return [Counter(labels[max(0, i - half):i + half + 1]).most_common(1)[0][0] for i in range(len(labels))]


def writer(path, size, fps, crf=16):
    gen = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                      quality=None, macro_block_size=2, ffmpeg_log_level="error",
                                      output_params=["-crf", str(crf), "-preset", "veryfast", "-movflags", "+faststart"])
    gen.send(None)
    return gen


def to_rgb_u8(img):
    out = np.uint8(np.round(np.clip(img, 0, 1) * 255))
    return np.dstack([out] * 3) if out.ndim == 2 else out


class Compositor:
    """Side-by-side frame: noisy | cleaned, a header and a badge with the noise type and the method."""

    def __init__(self, w, h, labels):
        # header height kept even, so the side-by-side frame has even height and width (H.264 needs both)
        self.w, self.h, self.labels, self.gap, self.top = w, h, labels, 8, max(32, h // 22 * 2)
        self.font = ImageFont.truetype(str(FONT), max(13, self.top // 2))
        self.small = ImageFont.truetype(str(FONT), max(12, self.top // 2 - 2))
        self.size = (2 * w + self.gap, h + self.top)

    def __call__(self, noisy, clean, noise, method):
        canvas = Image.new("RGB", self.size, (23, 32, 44))
        canvas.paste(Image.fromarray(noisy), (0, self.top))
        canvas.paste(Image.fromarray(clean), (self.w + self.gap, self.top))
        draw = ImageDraw.Draw(canvas)
        y = (self.top - self.font.size) // 2 - 1
        draw.text((10, y), self.labels["noisy"], font=self.font, fill=(242, 244, 247))
        draw.text((self.w + self.gap + 10, y), self.labels["clean"], font=self.font, fill=(242, 244, 247))
        text = self.labels["noise"][noise] + (f"  →  {self.labels['methods'][method]}" if method else "")
        box = draw.textbbox((0, 0), text, font=self.small)
        bw, bh = box[2] - box[0] + 20, box[3] - box[1] + 14
        x0, y0 = self.w + self.gap + 10, self.top + self.h - bh - 10
        draw.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), radius=bh // 2, fill=COLORS[noise])
        draw.text((x0 + 10, y0 + 7 - box[1]), text, font=self.small, fill=(255, 255, 255))
        return np.asarray(canvas)


def segments(types, methods, fps):
    out, start = [], 0
    for i in range(1, len(types) + 1):
        if i == len(types) or types[i] != types[start]:
            used = Counter(m for m in methods[start:i] if m).most_common(1)
            out.append(dict(noise=types[start], method=used[0][0] if used else None, start=start / fps, end=i / fps,
                            frames=i - start))
            start = i
    return out


class TestNoise:
    """Known noise for testing, added between two moments of the video (in seconds).

    Every frame gets a new random pattern, as with a real sensor. Salt and pepper turns whole pixels black or
    white (all three colour channels together); periodic stripes stay in place, like electrical interference.
    """

    def __init__(self, noise, level, start, end, fps, seed=0):
        self.noise, self.level, self.start, self.end, self.fps, self.seed = noise, level, start, end, fps, seed

    def label(self, i):
        return self.noise if self.start <= i / self.fps < self.end else "none"

    def __call__(self, i, frame):
        if self.label(i) == "none":
            return frame
        img = to_float(frame)
        if self.noise == "sp":
            u = np.random.default_rng(self.seed + i).random(img.shape[:2])
            img = img.copy()
            img[u < self.level / 2] = 0
            img[(u >= self.level / 2) & (u < self.level)] = 1
        elif self.noise == "periodic":
            img = add_periodic(img, self.level, self.seed)
        else:
            img = add_noise(img, self.noise, self.level, self.seed + i)
        return to_rgb_u8(img)


def process_video(path, out_dir, labels=LABELS_EN, progress=None, test=None):
    """Detect, smooth, clean. Returns the paths of the cleaned and side-by-side videos and a summary.

    test: optional dict(noise, level, start, end) with start and end as fractions of the video length; this noise
    is added before detection and the summary gets a "test" part (frames labelled correctly, PSNR).
    """
    start = time.perf_counter()
    frames, fps = read_frames(path)
    n, (h, w) = len(frames), frames[0].shape[:2]
    add = TestNoise(test["noise"], test["level"], test["start"] * n / fps, test["end"] * n / fps, fps) if test else None
    noisy_frame = (lambda i: add(i, frames[i])) if add else (lambda i: frames[i])
    detections, grain_levels = [], []
    for i in range(n):
        # Video codecs keep the brightness at full resolution but store colour at quarter resolution (4:2:0),
        # which smears impulses in the colour channels; so the noise type is detected on the brightness.
        img = to_float(noisy_frame(i))
        det = detect(img.mean(axis=2) if img.ndim == 3 else img)
        # no visible per-pixel noise: look for grain that changes from frame to frame
        grain_levels.append(temporal_noise(noisy_frame(i - 1 if i else 1), noisy_frame(i))
                            if det["noise"] == "none" and n > 1 else 0.0)
        detections.append(det)
        if progress and (i % 5 == 0 or i == n - 1):
            progress(0.35 * (i + 1) / n)
    # grain usually covers the whole clip, so it is decided over half a second; short bursts (fast pans) drop out
    grain = smooth([lv > GRAIN_MIN for lv in grain_levels], GRAIN_VOTE)
    detections = [dict(d, noise="gaussian", level=lv) if d["noise"] == "none" and g else d
                  for d, g, lv in zip(detections, grain, grain_levels)]
    raw = [d["noise"] for d in detections]
    types = smooth(raw)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(path).stem}_{int(time.time() * 1000) % 100000}"
    clean_path, compare_path = out_dir / f"{stem}_clean.mp4", out_dir / f"{stem}_compare.mp4"
    compose = Compositor(w, h, labels)
    w_clean, w_compare = writer(clean_path, (w, h), fps), writer(compare_path, compose.size, fps)
    noisy_path = out_dir / f"{stem}_noisy.mp4"
    w_noisy = writer(noisy_path, (w, h), fps, crf=8) if add else None  # high quality, so the noise survives
    methods, scores = [], []
    levels = [d["level"] for d, g in zip(detections, grain) if g]
    grain_level = float(np.median(levels)) if levels else 0.0
    window = {}
    for i, (det, noise) in enumerate(zip(detections, types)):
        frame = noisy_frame(i)
        if noise == "gaussian" and grain[i]:  # coarse grain: use the neighbouring frames
            for j in (i - 1, i, i + 1):
                if 0 <= j < n and j not in window:
                    window[j] = noisy_frame(j)
            method = "temporal_nlm"
            trio = [window[max(i - 1, 0)], window[i], window[min(i + 1, n - 1)]]
            clean = temporal_nlm(trio, 1, grain_level)
            for j in [j for j in window if j < i - 1]:
                del window[j]
        else:
            method = choose_method(dict(det, noise=noise))
            clean = frame if method is None else to_rgb_u8(apply_method(to_float(frame), method))
        methods.append(method)
        if add and add.label(i) != "none":
            original = to_float(frames[i])
            scores.append((psnr(original, to_float(frame)), psnr(original, to_float(clean))))
        w_clean.send(np.ascontiguousarray(clean).tobytes())
        if w_noisy:
            w_noisy.send(np.ascontiguousarray(frame).tobytes())
        w_compare.send(np.ascontiguousarray(compose(frame, clean, noise, method)).tobytes())
        if progress and (i % 5 == 0 or i == n - 1):
            progress(0.35 + 0.65 * (i + 1) / n)
    w_clean.close(), w_compare.close()
    if w_noisy:
        w_noisy.close()
    summary = dict(frames=n, fps=fps, duration=n / fps, width=w, height=h, seconds=time.perf_counter() - start,
                   noisy_frames=sum(t != "none" for t in types), corrected=sum(a != b for a, b in zip(raw, types)),
                   segments=segments(types, methods, fps))
    if add:
        truth = [add.label(i) for i in range(n)]
        summary["test"] = dict(noise=add.noise, level=add.level, start=add.start, end=min(add.end, n / fps),
                               frames=sum(t != "none" for t in truth),
                               correct=sum(a == b for a, b in zip(types, truth)) / n,
                               psnr_noisy=float(np.mean([a for a, _ in scores])) if scores else None,
                               psnr_clean=float(np.mean([b for _, b in scores])) if scores else None,
                               segments=segments(truth, [None] * n, fps), noisy_file=str(noisy_path))
    return clean_path, compare_path, summary


def make_demo_video(path, source=ASSETS / "stefan.mp4", noisy=(1.0, 8.5), density=0.08):
    """The demo video: a real clip (the tennis sequence by default) with salt & pepper noise (black / white pixels)
    between the given seconds."""
    frames, fps = read_frames(source)
    h, w = frames[0].shape[:2]
    rng = np.random.default_rng(7)
    out = writer(path, (w, h), fps, crf=8)
    for i, frame in enumerate(frames):
        if noisy[0] <= i / fps < noisy[1]:
            frame = frame.copy()
            u = rng.random((h, w))
            frame[u < density / 2] = 0
            frame[(u >= density / 2) & (u < density)] = 255
        out.send(np.ascontiguousarray(frame).tobytes())
    out.close()
    return Path(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?")
    parser.add_argument("--demo", help="write the demo video to this path")
    parser.add_argument("--add", nargs=2, metavar=("TYPE", "LEVEL"), help="test: add noise (sp, gaussian, speckle, periodic)")
    parser.add_argument("--part", nargs=2, type=float, default=(0.2, 0.8), metavar=("START", "END"),
                        help="part of the video that gets the test noise, as fractions (default 0.2 0.8)")
    args = parser.parse_args()
    if args.demo:
        print("->", make_demo_video(args.demo))
    if args.video:
        test = dict(noise=args.add[0], level=float(args.add[1]), start=args.part[0], end=args.part[1]) if args.add else None
        clean, compare, s = process_video(args.video, Path(args.video).parent, test=test)
        print(f"{s['frames']} frames, {s['duration']:.1f} s, {s['width']}x{s['height']}, {s['seconds']:.1f} s processing, "
              f"{s['corrected']} frames corrected by smoothing")
        for seg in s["segments"]:
            print(f"  {seg['start']:5.2f}-{seg['end']:5.2f} s  {seg['noise']:8s} {seg['method']}")
        if "test" in s:
            r = s["test"]
            print(f"test: {r['noise']} {r['level']:g} in {r['start']:.2f}-{r['end']:.2f} s, frames labelled correctly "
                  f"{r['correct']:.1%}, PSNR {r['psnr_noisy']:.2f} -> {r['psnr_clean']:.2f} dB")
        print("->", clean, compare)
