"""BOP Dataset Viewer.

Browse RGB images with mask overlays, colourised depth and ground-truth
annotations from a BOP-format dataset produced by :class:`BopWriter`.

The layout shows RGB (with mask overlay) and colourised depth side by
side, with a GT info panel on the right.  A colour-bar on the depth
panel shows the near/far range.

Keyboard / mouse shortcuts:

    Left / k        previous frame
    Right / j       next frame
    m / Space       toggle masks
    Ctrl-S          save current RGB view
    Ctrl-Q          exit
    Mouse wheel     zoom in / out
    +/-             zoom in / out
    0               reset zoom to fit
"""

import colorsys
import json
import os
import random
import tkinter as tk
import tkinter.ttk as ttk
from pathlib import Path
from tkinter import filedialog, messagebox
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------

def _load_json(path: Path, keys_to_int: bool = False) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if keys_to_int and isinstance(data, dict):
        data = {int(k): v for k, v in data.items()}
    return data


def _prepare_colors(n: int) -> List[Tuple[int, int, int]]:
    hsv = [(x / max(n, 1), 0.9, 0.95) for x in range(n)]
    colors = [
        tuple(int(c * 255) for c in colorsys.hsv_to_rgb(*h)) for h in hsv
    ]
    rng = random.Random(42)
    rng.shuffle(colors)
    return colors


def _get_font(size: int = 12):
    try:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size=size)
        except OSError:
            return ImageFont.truetype("Arial.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


# ------------------------------------------------------------------
# Depth colourisation with scale bar
# ------------------------------------------------------------------

def _turbo_rgb(t: np.ndarray) -> np.ndarray:
    """Attempt at a turbo-ish colourmap: 0=blue, 0.5=green, 1=red."""
    r = np.clip(1.5 - np.abs(t - 0.75) * 4, 0, 1)
    g = np.clip(1.5 - np.abs(t - 0.5) * 4, 0, 1)
    b = np.clip(1.5 - np.abs(t - 0.25) * 4, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _colorise_depth(
    depth: np.ndarray, depth_scale: float,
) -> Tuple[Image.Image, float, float]:
    """Colourised RGB image and the (lo, hi) depth range **in metres**.

    BOP convention: ``real_depth_mm = pixel_value * depth_scale``.
    """
    d_mm = depth.astype(np.float64) * depth_scale  # mm
    d_m = d_mm / 1000.0  # metres
    valid = d_m > 0
    if not valid.any():
        blank = Image.fromarray(
            np.zeros((*depth.shape, 3), dtype=np.uint8), "RGB"
        )
        return blank, 0.0, 0.0
    lo, hi = float(d_m[valid].min()), float(d_m[valid].max())
    span = hi - lo if hi > lo else 1.0
    normed = np.clip((d_m - lo) / span, 0, 1)
    rgb = (_turbo_rgb(normed) * 255).astype(np.uint8)
    rgb[~valid] = 0
    return Image.fromarray(rgb, "RGB"), lo, hi


def _draw_scale_bar(
    img: Image.Image, lo: float, hi: float, unit: str = "m",
) -> Image.Image:
    """Draw a vertical colour-bar with tick labels on the right edge."""
    if lo == hi == 0.0:
        return img
    img = img.convert("RGBA")
    w, h = img.size
    bar_w, margin = 20, 8
    bar_h = max(h - 60, 40)
    bar_x = w - bar_w - margin
    bar_y = 30

    draw = ImageDraw.Draw(img)
    font = _get_font(11)

    # Draw gradient strip.
    for row in range(bar_h):
        t = row / max(bar_h - 1, 1)  # 0=top (near) to 1=bottom (far)
        r, g, b = (_turbo_rgb(np.array([t]))[0] * 255).astype(int)
        draw.line(
            [(bar_x, bar_y + row), (bar_x + bar_w, bar_y + row)],
            fill=(int(r), int(g), int(b), 255),
        )

    # Border.
    draw.rectangle(
        [bar_x - 1, bar_y - 1, bar_x + bar_w + 1, bar_y + bar_h],
        outline=(200, 200, 200, 255),
    )

    # Tick labels.
    n_ticks = 5
    for i in range(n_ticks):
        frac = i / (n_ticks - 1)
        val = lo + frac * (hi - lo)
        ty = bar_y + int(frac * (bar_h - 1))
        label = f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}"
        draw.text(
            (bar_x - margin - 2, ty - 6), label,
            fill=(220, 220, 220, 255), font=font, anchor="rm",
        )
        draw.line(
            [(bar_x - 3, ty), (bar_x, ty)],
            fill=(200, 200, 200, 255),
        )

    # Unit label.
    draw.text(
        (bar_x + bar_w // 2, bar_y - 10), unit,
        fill=(220, 220, 220, 255), font=font, anchor="mb",
    )
    return img


# ------------------------------------------------------------------
# BOP data model
# ------------------------------------------------------------------

class BopData:
    """Load and iterate over the frames of one or more BOP chunk directories.

    Frames are ordered by chunk, in the given chunk order, and by frame ID
    within a chunk. Navigation wraps around at both ends.
    """

    def __init__(self, chunk_dirs: Sequence[str | os.PathLike]) -> None:
        self.scene_gt: Dict[Path, Dict[int, list]] = {}
        self.scene_camera: Dict[Path, Dict[int, dict]] = {}
        # Every frame as (chunk directory, frame ID within that chunk).
        self.frames: List[Tuple[Path, int]] = []
        for chunk_dir in map(Path, chunk_dirs):
            gt_path = chunk_dir / "scene_gt.json"
            cam_path = chunk_dir / "scene_camera.json"
            if not gt_path.exists():
                raise FileNotFoundError(f"scene_gt.json not found in {chunk_dir}")
            self.scene_gt[chunk_dir] = _load_json(gt_path, keys_to_int=True)
            self.scene_camera[chunk_dir] = (
                _load_json(cam_path, keys_to_int=True) if cam_path.exists() else {}
            )
            self.frames.extend(
                (chunk_dir, fid) for fid in sorted(self.scene_gt[chunk_dir])
            )
        if not self.frames:
            raise ValueError(f"No frames in {[str(c) for c in chunk_dirs]}")

        self._idx = 0

        # Collect unique obj_ids for colouring, so colours stay the same
        # across chunks.
        all_ids: set = set()
        for chunk_gt in self.scene_gt.values():
            for gts in chunk_gt.values():
                for gt in gts:
                    all_ids.add(gt["obj_id"])
        self.obj_ids = sorted(all_ids)
        palette = _prepare_colors(len(self.obj_ids))
        self.id_to_color: Dict[int, Tuple[int, int, int]] = dict(
            zip(self.obj_ids, palette)
        )

    @property
    def chunk_dir(self) -> Path:
        """Chunk directory of the current frame."""
        return self.frames[self._idx][0]

    @property
    def frame_id(self) -> int:
        """Frame ID of the current frame within its chunk."""
        return self.frames[self._idx][1]

    @property
    def camera(self) -> dict:
        """scene_camera.json entry of the current frame, empty if missing."""
        return self.scene_camera[self.chunk_dir].get(self.frame_id, {})

    def next(self) -> int:
        self._idx = (self._idx + 1) % len(self.frames)
        return self.frame_id

    def prev(self) -> int:
        self._idx = (self._idx - 1) % len(self.frames)
        return self.frame_id

    @property
    def position_label(self) -> str:
        return f"{self._idx + 1}/{len(self.frames)}"

    def _find_rgb(self, fid: int) -> Optional[Path]:
        rgb_dir = self.chunk_dir / "rgb"
        if not rgb_dir.is_dir():
            return None
        for ext in (".png", ".jpg", ".jpeg"):
            p = rgb_dir / f"{fid:06d}{ext}"
            if p.exists():
                return p
        return None

    def _find_depth(self, fid: int) -> Optional[Path]:
        depth_dir = self.chunk_dir / "depth"
        p = depth_dir / f"{fid:06d}.png"
        return p if p.exists() else None

    def load_frame(self) -> dict:
        """Load the images, masks and annotations of the current frame."""
        fid = self.frame_id
        result: dict = {"frame_id": fid}

        rgb_path = self._find_rgb(fid)
        if rgb_path:
            result["rgb"] = Image.open(rgb_path).convert("RGB")

        depth_path = self._find_depth(fid)
        if depth_path:
            depth_raw = np.array(Image.open(depth_path))
            result["depth_raw"] = depth_raw
            depth_vis, lo, hi = _colorise_depth(
                depth_raw, self.camera.get("depth_scale", 1.0)
            )
            result["depth_vis"] = depth_vis
            result["depth_lo"] = lo
            result["depth_hi"] = hi

        masks: List[Optional[np.ndarray]] = []
        gts = self.scene_gt[self.chunk_dir].get(fid, [])
        for gt_idx in range(len(gts)):
            mask_path = (
                self.chunk_dir / "mask_visib" / f"{fid:06d}_{gt_idx:06d}.png"
            )
            if not mask_path.exists():
                mask_path = (
                    self.chunk_dir / "mask" / f"{fid:06d}_{gt_idx:06d}.png"
                )
            if mask_path.exists():
                masks.append(np.array(Image.open(mask_path).convert("L")))
            else:
                masks.append(None)
        result["masks"] = masks
        result["gts"] = gts
        return result


# ------------------------------------------------------------------
# Zoomable canvas helper
# ------------------------------------------------------------------

class _ZoomCanvas:
    """A canvas that displays a PIL image, fit-to-size with zoom."""

    def __init__(self, parent: tk.Widget, bg: str = "gray15") -> None:
        self.canvas = tk.Canvas(parent, bg=bg, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._source: Optional[Image.Image] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._zoom: float = 0.0  # 0 = fit; >0 = explicit scale
        self.canvas.bind("<Configure>", lambda _: self._redraw())
        self.canvas.bind("<MouseWheel>", self._on_scroll)
        # Linux scroll events.
        self.canvas.bind("<Button-4>", lambda _: self._apply_zoom(1.1))
        self.canvas.bind("<Button-5>", lambda _: self._apply_zoom(1 / 1.1))

    def set_image(self, img: Optional[Image.Image]) -> None:
        self._source = img
        self._redraw()

    def reset_zoom(self) -> None:
        self._zoom = 0.0
        self._redraw()

    def _on_scroll(self, event) -> None:
        factor = 1.1 if event.delta > 0 else 1 / 1.1
        self._apply_zoom(factor)

    def _apply_zoom(self, factor: float) -> None:
        if self._source is None:
            return
        if self._zoom == 0.0:
            self._zoom = self._fit_scale()
        self._zoom = max(0.05, min(self._zoom * factor, 10.0))
        self._redraw()

    def _fit_scale(self) -> float:
        if self._source is None:
            return 1.0
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return 1.0
        iw, ih = self._source.size
        return min(cw / iw, ch / ih)

    def _redraw(self) -> None:
        self.canvas.delete("all")
        if self._source is None:
            return
        scale = self._zoom if self._zoom > 0 else self._fit_scale()
        iw, ih = self._source.size
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = self._source.resize((nw, nh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        # Centre in canvas.
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        x = max(0, (cw - nw) // 2)
        y = max(0, (ch - nh) // 2)
        self.canvas.create_image(x, y, anchor=tk.NW, image=self._photo)


# ------------------------------------------------------------------
# Main viewer
# ------------------------------------------------------------------

class BopViewer:
    """Tkinter viewer for the frames of one or more BOP chunks."""

    def __init__(self, root: tk.Tk, data: BopData) -> None:
        self.root = root
        self.data = data

        self.show_masks = True
        self.mask_alpha = 128

        # --- Top bar: mask slider ---
        ctrl_frame = ttk.Frame(root)
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=2, pady=2)
        ttk.Label(ctrl_frame, text="Mask opacity:").pack(side=tk.LEFT)
        self._mask_slider = tk.Scale(
            ctrl_frame, from_=0, to=255, orient=tk.HORIZONTAL,
            showvalue=False, length=120, command=lambda _: self._refresh(),
        )
        self._mask_slider.set(self.mask_alpha)
        self._mask_slider.pack(side=tk.LEFT, padx=4)

        zoom_lbl = ttk.Label(ctrl_frame, text="Zoom: scroll wheel  |  0: fit")
        zoom_lbl.pack(side=tk.RIGHT, padx=8)

        # --- Main area: images + info ---
        body = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True)

        # RGB panel.
        rgb_frame = ttk.LabelFrame(body, text=" RGB ", padding=0)
        self._rgb_view = _ZoomCanvas(rgb_frame)
        body.add(rgb_frame, weight=3)

        # Depth panel.
        depth_frame = ttk.LabelFrame(body, text=" Depth ", padding=0)
        self._depth_view = _ZoomCanvas(depth_frame)
        body.add(depth_frame, weight=3)

        # Info panel.
        info_frame = ttk.LabelFrame(body, text=" GT Info ", padding=4)
        self._info_text = tk.Text(
            info_frame, width=32, state=tk.DISABLED, wrap=tk.WORD,
            font=("Consolas", 9), borderwidth=0,
        )
        self._info_text.pack(fill=tk.BOTH, expand=True)
        body.add(info_frame, weight=0)

        # --- Statusbar ---
        self._status_var = tk.StringVar()
        ttk.Label(
            root, textvariable=self._status_var, background="gray75",
            padding=(4, 2),
        ).pack(side=tk.BOTTOM, fill=tk.X)

        # --- Bindings ---
        root.bind("<Right>", lambda _: self._go(1))
        root.bind("<j>", lambda _: self._go(1))
        root.bind("<Left>", lambda _: self._go(-1))
        root.bind("<k>", lambda _: self._go(-1))
        root.bind("<m>", lambda _: self._toggle_masks())
        root.bind("<space>", lambda _: self._toggle_masks())
        root.bind("<Control-s>", lambda _: self._save())
        root.bind("<Control-q>", lambda _: root.quit())
        root.bind("<Control-w>", lambda _: root.quit())
        root.bind("<plus>", lambda _: self._zoom_both(1.15))
        root.bind("<equal>", lambda _: self._zoom_both(1.15))
        root.bind("<minus>", lambda _: self._zoom_both(1 / 1.15))
        root.bind("<0>", lambda _: self._reset_zoom())

        self._composed: Optional[Image.Image] = None
        # Delay first draw until canvas is mapped and has a real size. The
        # split/shard selector of view_bop can replace this viewer earlier.
        first_draw = root.after(50, self._refresh)
        body.bind("<Destroy>", lambda _event: root.after_cancel(first_draw))

    # Navigation & toggles

    def _go(self, direction: int) -> None:
        if direction > 0:
            self.data.next()
        else:
            self.data.prev()
        self._refresh()

    def _toggle_masks(self) -> None:
        self.show_masks = not self.show_masks
        self._refresh()

    def _zoom_both(self, factor: float) -> None:
        self._rgb_view._apply_zoom(factor)
        self._depth_view._apply_zoom(factor)

    def _reset_zoom(self) -> None:
        self._rgb_view.reset_zoom()
        self._depth_view.reset_zoom()

    def _save(self) -> None:
        if self._composed is None:
            return
        f = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("All", "*.*")],
        )
        if f:
            self._composed.save(f)

    # Compose & display

    def _compose_rgb(self, frame: dict) -> Image.Image:
        if "rgb" in frame:
            base = frame["rgb"].convert("RGBA")
        else:
            base = Image.new("RGBA", (640, 480), (40, 40, 40, 255))

        if not self.show_masks or not frame.get("masks"):
            return base

        gts = frame["gts"]
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        for gt_idx, mask_arr in enumerate(frame["masks"]):
            if mask_arr is None or gt_idx >= len(gts):
                continue
            obj_id = gts[gt_idx]["obj_id"]
            color = self.data.id_to_color.get(obj_id, (255, 255, 0))
            fill = (*color, self.mask_alpha)
            mask_img = Image.fromarray(
                (mask_arr > 127).astype(np.uint8) * 255, "L"
            )
            overlay.paste(fill, (0, 0), mask_img)
        base = Image.alpha_composite(base, overlay)

        draw = ImageDraw.Draw(base)
        font = _get_font(12)
        for gt_idx, mask_arr in enumerate(frame["masks"]):
            if mask_arr is None or gt_idx >= len(gts):
                continue
            ys, xs = np.where(mask_arr > 127)
            if len(xs) == 0:
                continue
            cx, cy = int(xs.mean()), int(ys.mean())
            obj_id = gts[gt_idx]["obj_id"]
            draw.text(
                (cx, cy), str(obj_id),
                fill=(255, 255, 255, 255), font=font,
            )
        return base

    def _compose_depth(self, frame: dict) -> Image.Image:
        if "depth_vis" not in frame:
            return Image.new("RGBA", (640, 480), (40, 40, 40, 255))
        lo = frame.get("depth_lo", 0.0)
        hi = frame.get("depth_hi", 0.0)
        img = _draw_scale_bar(frame["depth_vis"], lo, hi, unit="m")
        return img

    def _refresh(self) -> None:
        self.mask_alpha = self._mask_slider.get()
        fid = self.data.frame_id
        frame = self.data.load_frame()

        rgb_img = self._compose_rgb(frame)
        depth_img = self._compose_depth(frame)

        # Match depth size to RGB.
        if depth_img.size != rgb_img.size:
            depth_img = depth_img.resize(rgb_img.size, Image.NEAREST)

        self._composed = rgb_img
        self._rgb_view.set_image(rgb_img)
        self._depth_view.set_image(depth_img)

        # Statusbar.
        gts = frame["gts"]
        self._status_var.set(
            f"Frame {fid:06d}  |  {self.data.position_label}  |  "
            f"{len(gts)} objects  |  "
            f"masks: {'on' if self.show_masks else 'off'}"
        )

        # Info panel.
        self._info_text.config(state=tk.NORMAL)
        self._info_text.delete("1.0", tk.END)
        lines = [
            f"chunk: {self.data.chunk_dir.parent.name}/{self.data.chunk_dir.name}",
            f"frame: {fid:06d}",
            "",
        ]
        cam = self.data.camera
        if cam:
            lines.append(f"depth_scale: {cam.get('depth_scale', '?')}")
            K = cam.get("cam_K")
            if K:
                lines.append(f"fx={K[0]:.1f}  fy={K[4]:.1f}")
                lines.append(f"cx={K[2]:.1f}  cy={K[5]:.1f}")
            lines.append("")
        # Infer annotation unit from the magnitude of the first t_z.
        first_tz = 0.0
        if gts:
            first_tz = abs(gts[0].get("cam_t_m2c", [0, 0, 0])[2])
        pose_unit = "mm" if first_tz > 10 else "m"
        lines.append(f"--- {len(gts)} objects ({pose_unit}) ---")
        for i, gt in enumerate(gts):
            t = gt.get("cam_t_m2c", [0, 0, 0])
            lines.append(
                f"[{i}] obj_id={gt['obj_id']}  "
                f"t=[{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}]"
            )
        self._info_text.insert(tk.END, "\n".join(lines))
        self._info_text.config(state=tk.DISABLED)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def find_bop_chunks(dataset_dir: str | os.PathLike) -> List[Path]:
    """Find all BOP chunk directories under a dataset path."""
    root = Path(dataset_dir)
    chunks: List[Path] = []

    if (root / "scene_gt.json").exists():
        chunks.append(root)
        return chunks

    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "scene_gt.json").exists():
            chunks.append(child)

    if not chunks:
        for shard in sorted(root.iterdir()):
            if not shard.is_dir():
                continue
            for child in sorted(shard.iterdir()):
                if child.is_dir() and (child / "scene_gt.json").exists():
                    chunks.append(child)

    return chunks


def view_bop(
    dataset_dir: str | os.PathLike,
    *,
    title: str = "BOP Viewer",
) -> None:
    """Launch the BOP viewer for all frames found under *dataset_dir*.

    *dataset_dir* can be a chunk directory, a directory of chunks such as a
    shard or a split, or a directory of such directories, such as the merged
    dataset with its train, val and test splits or the shards directory.
    The viewer opens with all frames. When the chunks belong to several
    splits or shards, a selector restricts the view to one of them.
    """
    root_path = Path(dataset_dir)
    chunks = find_bop_chunks(root_path)

    root = tk.Tk()
    root.title(title)
    root.geometry("1400x700")

    if not chunks:
        messagebox.showerror(
            "Error!",
            f"No BOP chunks (scene_gt.json) found under:\n{root_path}",
        )
        root.destroy()
        raise FileNotFoundError(f"No BOP chunks found under {root_path}")

    # Chunks of each split or shard, keyed by its directory name.
    chunks_by_group: Dict[str, List[Path]] = {}
    for chunk in chunks:
        chunks_by_group.setdefault(chunk.parent.name, []).append(chunk)

    if len(chunks_by_group) > 1:
        all_label = f"All ({len(chunks_by_group)} splits/shards)"
        selector_frame = ttk.Frame(root)
        selector_frame.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(selector_frame, text="Show:").pack(side=tk.LEFT, padx=4)
        group_var = tk.StringVar(value=all_label)
        combo = ttk.Combobox(
            selector_frame,
            textvariable=group_var,
            values=[all_label, *chunks_by_group],
            state="readonly",
            width=60,
        )
        combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        def _load_group(_event=None) -> None:
            for w in root.winfo_children():
                if w is not selector_frame:
                    w.destroy()
            selected = chunks_by_group.get(group_var.get(), chunks)
            BopViewer(root, BopData(selected))

        combo.bind("<<ComboboxSelected>>", _load_group)
        _load_group()
    else:
        BopViewer(root, BopData(chunks))

    root.mainloop()
