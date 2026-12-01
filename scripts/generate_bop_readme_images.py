"""Generate README images from a BOP shard.

For each selected frame, produces three images:
  - bop_synth_NNN.webp   — raw synthetic RGB
  - bop_seg_NNN.webp     — RGB with coloured instance masks and ID labels
  - bop_depth_NNN.webp   — colourised depth map with a metre-scale bar

The input is a single BOP shard directory, which holds camera.json and the
chunk directories, for example output/my_dataset/6D_pose/shards/<shard>.

Usage:
    python scripts/generate_bop_readme_images.py <shard_dir> [options]

Examples:
    # Auto-pick 4 frames with the most objects:
    python scripts/generate_bop_readme_images.py output/my_dataset/6D_pose/shards/<shard>

    # Choose specific frames (chunk:frame):
    python scripts/generate_bop_readme_images.py output/my_dataset/6D_pose/shards/<shard> \
        --frames 0:0 0:5 0:12

    # Custom output directory and count:
    python scripts/generate_bop_readme_images.py output/my_dataset/6D_pose/shards/<shard> \
        --out-dir images --count 4
"""

import argparse
import colorsys
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ------------------------------------------------------------------
# Colour helpers
# ------------------------------------------------------------------

def _make_palette(obj_ids: List[int]) -> Dict[int, Tuple[int, int, int]]:
    n = len(obj_ids)
    hsv = [(x / max(n, 1), 0.9, 0.95) for x in range(n)]
    colors = [
        tuple(int(c * 255) for c in colorsys.hsv_to_rgb(*h)) for h in hsv
    ]
    rng = random.Random(42)
    rng.shuffle(colors)
    return dict(zip(sorted(obj_ids), colors))


def _get_font(size: int = 11):
    try:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size=size)
        except OSError:
            return ImageFont.truetype("Arial.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _turbo_rgb(t: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(t - 0.75) * 4, 0, 1)
    g = np.clip(1.5 - np.abs(t - 0.5) * 4, 0, 1)
    b = np.clip(1.5 - np.abs(t - 0.25) * 4, 0, 1)
    return np.stack([r, g, b], axis=-1)


# ------------------------------------------------------------------
# Depth colourisation + scale bar
# ------------------------------------------------------------------

def _colorise_depth(
    depth_arr: np.ndarray, depth_scale: float,
) -> Tuple[Image.Image, float, float]:
    d_m = depth_arr.astype(np.float64) * depth_scale / 1000.0
    valid = d_m > 0
    if not valid.any():
        blank = Image.fromarray(
            np.zeros((*depth_arr.shape, 3), dtype=np.uint8), "RGB"
        )
        return blank, 0.0, 0.0
    lo, hi = float(d_m[valid].min()), float(d_m[valid].max())
    span = hi - lo if hi > lo else 1.0
    normed = np.clip((d_m - lo) / span, 0, 1)
    rgb = (_turbo_rgb(normed) * 255).astype(np.uint8)
    rgb[~valid] = 0
    return Image.fromarray(rgb, "RGB"), lo, hi


def _draw_scale_bar(img: Image.Image, lo: float, hi: float) -> Image.Image:
    if lo == hi == 0.0:
        return img
    img = img.convert("RGBA")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    font = _get_font(11)

    bar_w, margin = 18, 6
    bar_h = max(h - 50, 40)
    bar_x = w - bar_w - margin
    bar_y = 25

    for row in range(bar_h):
        t = row / max(bar_h - 1, 1)
        c = (_turbo_rgb(np.array([t]))[0] * 255).astype(int)
        draw.line(
            [(bar_x, bar_y + row), (bar_x + bar_w, bar_y + row)],
            fill=(int(c[0]), int(c[1]), int(c[2]), 255),
        )
    draw.rectangle(
        [bar_x - 1, bar_y - 1, bar_x + bar_w + 1, bar_y + bar_h],
        outline=(200, 200, 200, 255),
    )
    for i in range(5):
        frac = i / 4
        val = lo + frac * (hi - lo)
        ty = bar_y + int(frac * (bar_h - 1))
        draw.text(
            (bar_x - margin, ty - 6), f"{val:.2f}",
            fill=(220, 220, 220, 255), font=font, anchor="rm",
        )
        draw.line(
            [(bar_x - 3, ty), (bar_x, ty)], fill=(200, 200, 200, 255),
        )
    draw.text(
        (bar_x + bar_w // 2, bar_y - 8), "m",
        fill=(220, 220, 220, 255), font=font, anchor="mb",
    )
    return img


# ------------------------------------------------------------------
# Segmentation overlay
# ------------------------------------------------------------------

def _compose_segmentation(
    chunk_dir: Path,
    fid: int,
    gts: list,
    palette: Dict[int, Tuple[int, int, int]],
) -> Image.Image:
    # Find RGB.
    rgb_path = None
    for ext in (".png", ".jpg", ".jpeg"):
        p = chunk_dir / "rgb" / f"{fid:06d}{ext}"
        if p.exists():
            rgb_path = p
            break
    if rgb_path is None:
        raise FileNotFoundError(f"No RGB for chunk {chunk_dir.name} frame {fid}")

    rgb = Image.open(rgb_path).convert("RGBA")
    overlay = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
    font = _get_font(11)

    for gt_idx, obj in enumerate(gts):
        for mask_dir_name in ("mask_visib", "mask"):
            mask_path = chunk_dir / mask_dir_name / f"{fid:06d}_{gt_idx:06d}.png"
            if mask_path.exists():
                break
        else:
            continue
        mask_arr = np.array(Image.open(mask_path).convert("L"))
        color = palette.get(obj["obj_id"], (255, 255, 0))
        mask_bin = Image.fromarray((mask_arr > 127).astype(np.uint8) * 255, "L")
        overlay.paste((*color, 100), (0, 0), mask_bin)

    rgb = Image.alpha_composite(rgb, overlay)
    draw = ImageDraw.Draw(rgb)

    for gt_idx, obj in enumerate(gts):
        for mask_dir_name in ("mask_visib", "mask"):
            mask_path = chunk_dir / mask_dir_name / f"{fid:06d}_{gt_idx:06d}.png"
            if mask_path.exists():
                break
        else:
            continue
        mask_arr = np.array(Image.open(mask_path).convert("L"))
        ys, xs = np.where(mask_arr > 127)
        if len(xs) == 0:
            continue
        draw.text(
            (int(xs.mean()), int(ys.mean())), str(obj["obj_id"]),
            fill=(255, 255, 255, 255), font=font,
        )
    return rgb


# ------------------------------------------------------------------
# Frame selection
# ------------------------------------------------------------------

def _discover_frames(
    merged_dir: Path,
) -> List[Tuple[int, int, int]]:
    """Return (chunk_id, frame_id, num_objects) for every frame."""
    frames = []
    for chunk_path in sorted(merged_dir.iterdir()):
        if not chunk_path.is_dir() or not chunk_path.name.isdigit():
            continue
        gt_path = chunk_path / "scene_gt.json"
        if not gt_path.exists():
            continue
        chunk_id = int(chunk_path.name)
        with open(gt_path, "r") as f:
            gt = json.load(f)
        for fid_str, objs in gt.items():
            frames.append((chunk_id, int(fid_str), len(objs)))
    return frames


def _auto_pick(
    frames: List[Tuple[int, int, int]], count: int,
) -> List[Tuple[int, int]]:
    """Pick *count* frames with the most objects, spread across chunks."""
    # Sort by object count descending, then pick greedily avoiding
    # back-to-back same-chunk picks when possible.
    ranked = sorted(frames, key=lambda x: -x[2])
    picked: List[Tuple[int, int]] = []
    used_chunks: set = set()
    # First pass: diverse chunks.
    for chunk_id, fid, _ in ranked:
        if len(picked) >= count:
            break
        if chunk_id not in used_chunks:
            picked.append((chunk_id, fid))
            used_chunks.add(chunk_id)
    # Second pass: fill remaining from top-ranked.
    if len(picked) < count:
        for chunk_id, fid, _ in ranked:
            if len(picked) >= count:
                break
            if (chunk_id, fid) not in picked:
                picked.append((chunk_id, fid))
    return picked[:count]


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate README images from a BOP shard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "merged_dir", type=Path,
        help="Path to a BOP shard directory (contains camera.json and chunk dirs).",
    )
    parser.add_argument(
        "--frames", nargs="+", metavar="CHUNK:FRAME",
        help="Explicit frames to use, e.g. 0:0 1:0 5:2. "
             "Omit to auto-pick the most populated frames.",
    )
    parser.add_argument(
        "--count", type=int, default=4,
        help="Number of frames to auto-pick (ignored when --frames is set). Default: 4.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output directory for the webp images. Default: images/ in the "
             "parent of the shards directory.",
    )
    parser.add_argument(
        "--quality", type=int, default=90,
        help="WebP quality (0-100). Default: 90.",
    )
    args = parser.parse_args(argv)

    merged_dir = args.merged_dir.resolve()
    if not merged_dir.is_dir():
        print(f"Error: {merged_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = merged_dir.parents[1] / "images"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read camera.json for depth_scale.
    cam_path = merged_dir / "camera.json"
    depth_scale = 1.0
    if cam_path.exists():
        with open(cam_path, "r") as f:
            depth_scale = json.load(f).get("depth_scale", 1.0)

    # Select frames.
    all_frames = _discover_frames(merged_dir)
    if not all_frames:
        print(f"Error: no frames found in {merged_dir}.", file=sys.stderr)
        sys.exit(1)

    if args.frames:
        picks = []
        for spec in args.frames:
            chunk_str, frame_str = spec.split(":")
            picks.append((int(chunk_str), int(frame_str)))
    else:
        picks = _auto_pick(all_frames, args.count)

    print(f"Merged dir:  {merged_dir}")
    print(f"Output dir:  {out_dir}")
    print(f"Depth scale: {depth_scale}")
    print(f"Frames:      {', '.join(f'{c}:{f}' for c, f in picks)}")
    print()

    # Collect all obj_ids for a consistent palette.
    all_obj_ids: set = set()
    for chunk_id, fid in picks:
        gt_path = merged_dir / f"{chunk_id:06d}" / "scene_gt.json"
        with open(gt_path, "r") as f:
            gt = {int(k): v for k, v in json.load(f).items()}
        for obj in gt.get(fid, []):
            all_obj_ids.add(obj["obj_id"])
    palette = _make_palette(sorted(all_obj_ids))

    # Generate images.
    for idx, (chunk_id, fid) in enumerate(picks, start=1):
        chunk_dir = merged_dir / f"{chunk_id:06d}"
        gt_path = chunk_dir / "scene_gt.json"
        with open(gt_path, "r") as f:
            gt = {int(k): v for k, v in json.load(f).items()}
        gts = gt.get(fid, [])

        # 1) Synthetic RGB.
        rgb_path = None
        for ext in (".png", ".jpg", ".jpeg"):
            p = chunk_dir / "rgb" / f"{fid:06d}{ext}"
            if p.exists():
                rgb_path = p
                break
        synth = Image.open(rgb_path).convert("RGB")
        synth_out = out_dir / f"bop_synth_{idx:03d}.webp"
        synth.save(synth_out, "WEBP", quality=args.quality)

        # 2) Segmentation overlay.
        seg = _compose_segmentation(chunk_dir, fid, gts, palette).convert("RGB")
        seg_out = out_dir / f"bop_seg_{idx:03d}.webp"
        seg.save(seg_out, "WEBP", quality=args.quality)

        # 3) Depth with scale bar.
        depth_arr = np.array(
            Image.open(chunk_dir / "depth" / f"{fid:06d}.png")
        )
        depth_vis, lo, hi = _colorise_depth(depth_arr, depth_scale)
        depth_vis = _draw_scale_bar(depth_vis, lo, hi)
        if depth_vis.size != synth.size:
            depth_vis = depth_vis.resize(synth.size, Image.LANCZOS)
        depth_out = out_dir / f"bop_depth_{idx:03d}.webp"
        depth_vis.convert("RGB").save(depth_out, "WEBP", quality=args.quality)

        print(
            f"[{idx}/{len(picks)}] chunk {chunk_id} frame {fid} "
            f"({len(gts)} objects) -> "
            f"{synth_out.name}, {seg_out.name}, {depth_out.name}"
        )

    print(f"\nDone! {len(picks) * 3} images written to {out_dir}")


if __name__ == "__main__":
    main()
