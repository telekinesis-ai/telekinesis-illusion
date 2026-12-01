#!/usr/bin/env python3
"""COCO Dataset Viewer.
https://github.com/trsvchn/coco-viewer
View images with bboxes from the COCO dataset.
"""

import argparse
import colorsys
import json
import logging
import os
import random
import tkinter as tk
import tkinter.ttk as ttk
from tkinter import filedialog, messagebox

# Private helper from the stdlib `turtle` module, reused here to auto-forward
# any tk.Canvas method not explicitly defined on ImagePanel to self._canvas.
from turtle import __forwardmethods
from pathlib import Path
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageTk

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

parser = argparse.ArgumentParser(
    description="View images with bboxes from the COCO dataset"
)
parser.add_argument(
    "-d",
    "--dataset",
    default=None,
    type=str,
    metavar="PATH",
    help="path to a COCO or YOLO dataset, split or shard directory",
)

from pycocotools import mask as mask_utils


def draw_masks(draw_layer: Image.Image, objects, obj_categories, ignore, alpha):
    """
    Draws instance masks using pycocotools decoding (handles polygon + RLE properly).
    We draw into an RGBA layer using Image.paste with a binary mask.
    """
    w, h = draw_layer.size

    for i, (c, obj) in enumerate(zip(obj_categories, objects)):
        if i in ignore:
            continue

        segm = obj.get("segmentation")
        if not segm:
            continue

        fill_rgba = tuple(list(c[-1]) + [alpha])

        # Decode segmentation into a binary numpy mask (H,W) in {0,1}
        try:
            if isinstance(segm, list):
                # polygons -> rle
                rles = mask_utils.frPyObjects(segm, h, w)
                rle = mask_utils.merge(rles)
            else:
                # rle dict (compressed counts string or uncompressed)
                rle = segm
                if isinstance(rle, dict) and isinstance(
                    rle.get("counts"), list
                ):
                    rle = mask_utils.frPyObjects(rle, h, w)

            m = mask_utils.decode(rle)
            # decode may return (H,W,1) for some inputs
            if m.ndim == 3:
                m = m[:, :, 0]
            m = (m > 0).astype(np.uint8) * 255
        except Exception:
            # If something is malformed, skip instead of killing the UI
            continue

        mask_img = Image.fromarray(m, mode="L")
        # Paste a solid color through the mask onto the RGBA draw_layer
        draw_layer.paste(fill_rgba, (0, 0), mask_img)


class Data:
    """Handles data related stuff."""

    def __init__(self, dataset_dir: str | os.PathLike, instances: dict):
        """
        Args:
            dataset_dir: Directory the image file names are relative to.
            instances: COCO annotations with "images", "annotations" and
                "categories".
        """
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.instances = instances
        self.images = ImageList(get_images(instances))
        self.categories = get_categories(instances)

        self.current_image = self.images.next()

    def prepare_image(self, object_based_coloring: bool = False):
        """Prepares image path, objects, colors."""
        img_id, img_name = self.current_image
        img_path = self.dataset_dir / img_name
        full_path = str(img_path)

        # Get objects and category ids
        objects = [
            obj
            for obj in self.instances["annotations"]
            if obj["image_id"] == img_id
        ]
        obj_categories_ids = [obj["category_id"] for obj in objects]

        # List of category ids of all objects
        img_obj_categories = [obj["category_id"] for obj in objects]
        # Current image categories (unique sorted category ids)
        img_categories = sorted(list(set(img_obj_categories)))

        # Get category name-color pairs for the objects
        names_colors = [self.categories[i] for i in obj_categories_ids]

        # Objects based coloring (instances)
        if object_based_coloring:
            names_colors_obj = []

            # Get new colors for the image
            obj_colors = prepare_colors(len(objects))

            # Update name-color pairs
            for i in range(len(objects)):
                names_colors_obj.append([names_colors[i][0], obj_colors[i]])

            names_colors = names_colors_obj

        return (
            full_path,
            objects,
            names_colors,
            img_obj_categories,
            img_categories,
        )

    def next_image(self):
        """Loads the next image in a list."""
        self.current_image = self.images.next()

    def previous_image(self):
        """Loads the previous image in a list."""
        self.current_image = self.images.prev()


def load_annotations(fname: str | os.PathLike) -> dict:
    """Loads annotations file."""
    logging.info(f"Parsing {fname}...")

    with open(fname, encoding="utf-8") as f:
        instances = json.load(f)
    return instances


def get_images(instances: dict) -> list:
    """Extracts all image ids and file names from annotations file."""
    return [(image["id"], image["file_name"]) for image in instances["images"]]


def open_image(full_img_path: str):
    """Opens image, creates draw context."""
    # Open image
    img_open = Image.open(full_img_path).convert("RGBA")
    # Create layer for bboxes and masks
    draw_layer = Image.new("RGBA", img_open.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(draw_layer)
    return img_open, draw_layer, draw


def prepare_colors(n_objects: int, shuffle: bool = True) -> list:
    """Get some colors."""
    # Get some colors
    hsv_tuples = [(x / n_objects, 1.0, 1.0) for x in range(n_objects)]
    colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
    colors = list(
        map(
            lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)),
            colors,
        )
    )

    # Shuffle colors
    if shuffle:
        random.seed(42)
        random.shuffle(colors)
        random.seed(None)

    return colors


def get_categories(instances: dict) -> dict:
    """Extracts categories from annotations file and prepares color for each one."""
    # Parse categories
    colors = prepare_colors(n_objects=80, shuffle=True)
    categories = list(
        zip(
            [
                [category["id"], category["name"]]
                for category in instances["categories"]
            ],
            colors,
        )
    )
    categories = dict([[cat[0][0], [cat[0][1], cat[1]]] for cat in categories])
    return categories


def draw_bboxes(
    draw, objects, labels, obj_categories, ignore, width, label_size
):
    """Puts rectangles on the image."""
    # Extracting bbox coordinates
    bboxes = [
        [
            obj["bbox"][0],
            obj["bbox"][1],
            obj["bbox"][0] + obj["bbox"][2],
            obj["bbox"][1] + obj["bbox"][3],
        ]
        for obj in objects
    ]
    # Draw bboxes
    for i, (c, b) in enumerate(zip(obj_categories, bboxes)):
        if i not in ignore:
            draw.rectangle(b, outline=c[-1], width=width)

            if labels:
                text = c[0]

                try:
                    try:
                        # Should work for Linux
                        font = ImageFont.truetype(
                            "DejaVuSans.ttf", size=label_size
                        )
                    except OSError:
                        # Should work for Windows
                        font = ImageFont.truetype("Arial.ttf", size=label_size)
                except OSError:
                    # Load default, note no resize option
                    font = ImageFont.load_default()

                def textsize(text, font):
                    im = Image.new(mode="P", size=(0, 0))
                    draw = ImageDraw.Draw(im)
                    _, _, width, height = draw.textbbox(
                        (0, 0), text=text, font=font
                    )
                    return width, height

                tw, th = textsize(text, font)
                tx0 = b[0]
                ty0 = b[1] - th

                tx0 = max(b[0], max(b[0], tx0)) if tx0 < 0 else tx0
                ty0 = max(b[1], max(0, ty0)) if ty0 < 0 else ty0

                tx1 = tx0 + tw
                ty1 = ty0 + th

                if tx1 > b[2]:
                    tx0 = max(0, tx0 - (tx1 - b[2]))
                    tx1 = tw if tx0 == 0 else b[2]

                draw.rectangle((tx0, ty0, tx1, ty1), fill=c[-1])
                draw.text((tx0, ty0), text, (255, 255, 255), font=font)


def rle_to_mask(rle, height, width):
    rows, cols = height, width
    rle_pairs = np.array(rle).reshape(-1, 2)
    img = np.zeros(rows * cols, dtype=np.uint8)
    index_offset = 0

    for index, length in rle_pairs:
        index_offset += index
        img[index_offset : index_offset + length] = 255
        index_offset += length

    img = img.reshape(cols, rows)
    img = img.T
    return img


class ImageList:
    """Handles iterating through the images."""

    def __init__(self, images: list):
        self.image_list = images or []
        self.n = -1
        self.max = len(self.image_list)

    def next(self):
        """Sets the next image as current."""
        self.n += 1

        if self.n < self.max:
            current_image = self.image_list[self.n]
        else:
            self.n = 0
            current_image = self.image_list[self.n]
        return current_image

    def prev(self):
        """Sets the previous image as current."""
        if self.n == 0:
            self.n = self.max - 1
            current_image = self.image_list[self.n]
        else:
            self.n -= 1
            current_image = self.image_list[self.n]
        return current_image


class ImagePanel(ttk.Frame):
    """ttk port of original turtle.ScrolledCanvas code."""

    def __init__(
        self, parent, width=768, height=480, canvwidth=600, canvheight=500
    ):
        super().__init__(parent, width=width, height=height)
        self._rootwindow = self.winfo_toplevel()
        self.width, self.height = width, height
        self.canvwidth, self.canvheight = canvwidth, canvheight
        self.bg = "gray15"
        self.pack(fill=tk.BOTH, expand=True)

        self._canvas = tk.Canvas(
            parent,
            width=width,
            height=height,
            bg=self.bg,
            relief="sunken",
            borderwidth=2,
        )
        self.hscroll = ttk.Scrollbar(
            parent, command=self._canvas.xview, orient=tk.HORIZONTAL
        )
        self.vscroll = ttk.Scrollbar(parent, command=self._canvas.yview)
        self._canvas.configure(
            xscrollcommand=self.hscroll.set, yscrollcommand=self.vscroll.set
        )

        self.rowconfigure(0, weight=1, minsize=0)
        self.columnconfigure(0, weight=1, minsize=0)
        self._canvas.grid(
            padx=1,
            in_=self,
            pady=1,
            row=0,
            column=0,
            rowspan=1,
            columnspan=1,
            sticky=tk.NSEW,
        )
        self.vscroll.grid(
            padx=1,
            in_=self,
            pady=1,
            row=0,
            column=1,
            rowspan=1,
            columnspan=1,
            sticky=tk.NSEW,
        )
        self.hscroll.grid(
            padx=1,
            in_=self,
            pady=1,
            row=1,
            column=0,
            rowspan=1,
            columnspan=1,
            sticky=tk.NSEW,
        )

        self.reset()
        self._rootwindow.bind("<Configure>", self.on_resize)

    def reset(self, canvwidth=None, canvheight=None, bg=None):
        """Adjusts canvas and scrollbars according to given canvas size."""
        if canvwidth:
            self.canvwidth = canvwidth
        if canvheight:
            self.canvheight = canvheight
        if bg:
            self.bg = bg
        self._canvas.config(
            bg=bg,
            scrollregion=(
                -self.canvwidth // 2,
                -self.canvheight // 2,
                self.canvwidth // 2,
                self.canvheight // 2,
            ),
        )
        self._canvas.xview_moveto(
            0.5 * (self.canvwidth - self.width + 30) / self.canvwidth
        )
        self._canvas.yview_moveto(
            0.5 * (self.canvheight - self.height + 30) / self.canvheight
        )
        self.adjust_scrolls()

    def adjust_scrolls(self):
        """Adjusts scrollbars according to window- and canvas-size."""
        cwidth = self._canvas.winfo_width()
        cheight = self._canvas.winfo_height()

        self._canvas.xview_moveto(
            0.5 * (self.canvwidth - cwidth) / self.canvwidth
        )
        self._canvas.yview_moveto(
            0.5 * (self.canvheight - cheight) / self.canvheight
        )

        if cwidth < self.canvwidth:
            self.hscroll.grid(
                padx=1,
                in_=self,
                pady=1,
                row=1,
                column=0,
                rowspan=1,
                columnspan=1,
                sticky=tk.NSEW,
            )
        else:
            self.hscroll.grid_forget()
        if cheight < self.canvheight:
            self.vscroll.grid(
                padx=1,
                in_=self,
                pady=1,
                row=0,
                column=1,
                rowspan=1,
                columnspan=1,
                sticky=tk.NSEW,
            )
        else:
            self.vscroll.grid_forget()

    def on_resize(self, event):
        self.adjust_scrolls()

    def bbox(self, *args):
        return self._canvas.bbox(*args)

    def cget(self, *args, **kwargs):
        return self._canvas.cget(*args, **kwargs)

    def config(self, *args, **kwargs):
        self._canvas.config(*args, **kwargs)

    def bind(self, *args, **kwargs):
        self._canvas.bind(*args, **kwargs)

    def unbind(self, *args, **kwargs):
        self._canvas.unbind(*args, **kwargs)

    def focus_force(self):
        self._canvas.focus_force()


__forwardmethods(ImagePanel, tk.Canvas, "_canvas")


class StatusBar(ttk.Frame):
    """Shows status line on the bottom."""

    def __init__(self, parent):
        super().__init__(parent)
        # self.configure(bd="gray75")
        self.pack(side=tk.BOTTOM, fill=tk.X)

        self.file_count = ttk.Label(self, borderwidth=5, background="gray75")
        self.file_count.pack(side=tk.RIGHT)
        self.description = ttk.Label(self, borderwidth=5, background="gray75")
        self.description.pack(side=tk.RIGHT)
        self.file_name = ttk.Label(self, borderwidth=5, background="gray75")
        self.file_name.pack(side=tk.LEFT)
        self.nobjects = ttk.Label(self, borderwidth=5, background="gray75")
        self.nobjects.pack(side=tk.LEFT)
        self.ncategories = ttk.Label(self, borderwidth=5, background="gray75")
        self.ncategories.pack(side=tk.LEFT)


class Menu(tk.Menu):
    def __init__(self, parent):
        super().__init__(parent)
        # Define menu structure
        self.file = self.file_menu()
        self.view = self.view_menu()

    def file_menu(self):
        """File Menu."""
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="Save", accelerator="Ctrl+S")
        menu.add_separator()
        menu.add_command(label="Exit", accelerator="Ctrl+Q")
        self.add_cascade(label="File", menu=menu)
        return menu

    def view_menu(self):
        """View Menu."""
        menu = tk.Menu(self, tearoff=False)
        menu.add_checkbutton(label="BBoxes", onvalue=True, offvalue=False)
        menu.add_checkbutton(label="Labels", onvalue=True, offvalue=False)
        menu.add_checkbutton(label="Masks", onvalue=True, offvalue=False)
        self.add_cascade(label="View", menu=menu)

        menu.colormenu = tk.Menu(menu, tearoff=0)
        menu.colormenu.add_radiobutton(label="Categories", value=False)
        menu.colormenu.add_radiobutton(label="Objects", value=True)

        menu.add_cascade(label="Coloring", menu=menu.colormenu)
        return menu


class ObjectsPanel(ttk.PanedWindow):
    """Panels with listed objects and categories for the image."""

    def __init__(self, parent):
        super().__init__(parent)
        self.pack(side=tk.RIGHT, fill=tk.Y)

        # Categories subpanel
        self.category_subpanel = ttk.Frame()
        ttk.Label(
            self.category_subpanel,
            text="categories",
            borderwidth=2,
            background="gray50",
        ).pack(side=tk.TOP, fill=tk.X)
        self.category_box = tk.Listbox(
            self.category_subpanel, selectmode=tk.EXTENDED, exportselection=0
        )
        self.category_box.pack(side=tk.TOP, fill=tk.Y, expand=True)
        self.add(self.category_subpanel)

        # Objects subpanel
        self.object_subpanel = ttk.Frame()
        ttk.Label(
            self.object_subpanel,
            text="objects",
            borderwidth=2,
            background="gray50",
        ).pack(side=tk.TOP, fill=tk.X)
        self.object_box = tk.Listbox(
            self.object_subpanel, selectmode=tk.EXTENDED, exportselection=0
        )
        self.object_box.pack(side=tk.TOP, fill=tk.Y, expand=True)
        self.add(self.object_subpanel)


class SlidersBar(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.pack(side=tk.BOTTOM, fill=tk.X)

        # Bbox thickness controller
        self.bbox_slider = tk.Scale(
            self,
            label="bbox",
            from_=0,
            to=25,
            tickinterval=5,
            orient=tk.HORIZONTAL,
        )
        self.bbox_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Label text size controller
        self.label_slider = tk.Scale(
            self,
            label="label",
            from_=10,
            to=100,
            tickinterval=25,
            orient=tk.HORIZONTAL,
        )
        self.label_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Mask transparency controller
        self.mask_slider = tk.Scale(
            self,
            label="mask",
            from_=0,
            to=255,
            tickinterval=50,
            orient=tk.HORIZONTAL,
        )
        self.mask_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)


class Controller:
    def __init__(
        self, data, root, image_panel, statusbar, menu, objects_panel, sliders
    ):
        self.data = data  # data layer
        self.root = root  # root window
        self.image_panel = image_panel  # image panel
        self.statusbar = statusbar  # statusbar on the bottom
        self.menu = menu  # main menu on the top
        self.objects_panel = objects_panel
        self.sliders = sliders

        # StatusBar Vars
        self.file_count_status = tk.StringVar()
        self.file_name_status = tk.StringVar()
        self.description_status = tk.StringVar()
        self.nobjects_status = tk.StringVar()
        self.ncategories_status = tk.StringVar()
        self.statusbar.file_count.configure(textvariable=self.file_count_status)
        self.statusbar.file_name.configure(textvariable=self.file_name_status)
        self.statusbar.description.configure(
            textvariable=self.description_status
        )
        self.statusbar.nobjects.configure(textvariable=self.nobjects_status)
        self.statusbar.ncategories.configure(
            textvariable=self.ncategories_status
        )

        # Menu Vars
        self.bboxes_on_global = tk.BooleanVar()  # Toggles bboxes globally
        self.bboxes_on_global.set(True)
        self.labels_on_global = tk.BooleanVar()  # Toggles category labels
        self.labels_on_global.set(True)
        self.masks_on_global = tk.BooleanVar()  # Toggles masks globally
        self.masks_on_global.set(True)
        self.coloring_on_global = (
            tk.BooleanVar()
        )  # Toggles objects/categories coloring
        self.coloring_on_global.set(
            False
        )  # False for categories (defaults), True for objects
        # Menu Configuration
        self.menu.file.entryconfigure("Save", command=self.save_image)
        self.menu.file.entryconfigure("Exit", command=self.exit)
        self.menu.view.entryconfigure(
            "BBoxes",
            variable=self.bboxes_on_global,
            command=self.menu_view_bboxes,
        )
        self.menu.view.entryconfigure(
            "Labels",
            variable=self.labels_on_global,
            command=self.menu_view_labels,
        )
        self.menu.view.entryconfigure(
            "Masks", variable=self.masks_on_global, command=self.menu_view_masks
        )
        self.menu.view.colormenu.entryconfigure(
            "Categories",
            variable=self.coloring_on_global,
            command=self.menu_view_coloring,
        )
        self.menu.view.colormenu.entryconfigure(
            "Objects",
            variable=self.coloring_on_global,
            command=self.menu_view_coloring,
        )
        self.root.configure(menu=self.menu)

        # Init local setup (for the current (active) image)
        self.bboxes_on_local = self.bboxes_on_global.get()
        self.labels_on_local = self.labels_on_global.get()
        self.masks_on_local = self.masks_on_global.get()
        self.coloring_on_local = self.coloring_on_global.get()

        # Objects Panel stuff
        self.selected_cats = None
        self.selected_objs = None
        self.category_box_content = tk.StringVar()
        self.object_box_content = tk.StringVar()
        self.objects_panel.category_box.configure(
            listvariable=self.category_box_content
        )
        self.objects_panel.object_box.configure(
            listvariable=self.object_box_content
        )

        # Sliders Setup
        self.bbox_thickness = tk.IntVar()
        self.bbox_thickness.set(3)
        self.label_size = tk.IntVar()
        self.label_size.set(15)
        self.mask_alpha = tk.IntVar()
        self.mask_alpha.set(128)
        self.sliders.bbox_slider.configure(
            variable=self.bbox_thickness, command=lambda e: self.update_img()
        )
        self.sliders.label_slider.configure(
            variable=self.label_size, command=lambda e: self.update_img()
        )
        self.sliders.mask_slider.configure(
            variable=self.mask_alpha, command=lambda e: self.update_img()
        )

        # Bind all events
        self.bind_events()

        # Compose the very first image
        self.current_composed_image = None
        self.current_img_obj_categories = None
        self.current_img_categories = None
        self.update_img()

    def set_locals(self):
        self.bboxes_on_local = self.bboxes_on_global.get()
        self.labels_on_local = self.labels_on_global.get()
        self.masks_on_local = self.masks_on_global.get()
        self.coloring_on_local = self.coloring_on_global.get()

        # Update sliders
        self.update_sliders_state()

    def compose_image(
        self,
        full_path,
        objects,
        names_colors,
        bboxes_on: bool = True,
        labels_on: bool = True,
        masks_on: bool = True,
        ignore: list = None,
        width: int = 1,
        alpha: int = 128,
        label_size: int = 15,
    ):
        ignore = ignore or []  # list of objects to ignore
        img_open, draw_layer, draw = open_image(full_path)
        # Draw masks
        if masks_on:
            draw_masks(draw_layer, objects, names_colors, ignore, alpha)
        # Draw bounding boxes
        if bboxes_on:
            draw_bboxes(
                draw,
                objects,
                labels_on,
                names_colors,
                ignore,
                width,
                label_size,
            )
        del draw
        # Resulting image
        self.current_composed_image = Image.alpha_composite(
            img_open, draw_layer
        )

    def update_img(self, local=True, width=None, alpha=None, label_size=None):
        """Triggers image composition and sets composed image as current."""
        bboxes_on = (
            self.bboxes_on_local if local else self.bboxes_on_global.get()
        )
        labels_on = (
            self.labels_on_local if local else self.labels_on_global.get()
        )
        masks_on = self.masks_on_local if local else self.masks_on_global.get()
        coloring = (
            self.coloring_on_local if local else self.coloring_on_global.get()
        )

        # Prepare image
        (
            full_path,
            objects,
            names_colors,
            img_obj_categories,
            img_categories,
        ) = self.data.prepare_image(coloring)
        self.current_img_obj_categories = img_obj_categories
        self.current_img_categories = img_categories

        if self.selected_objs is None:
            ignore = []
        else:
            ignore = [
                i
                for i in range(len(self.current_img_obj_categories))
                if i not in self.selected_objs
            ]

        width = self.bbox_thickness.get() if width is None else width
        alpha = self.mask_alpha.get() if alpha is None else alpha
        label_size = self.label_size.get() if label_size is None else label_size

        # Compose image
        self.compose_image(
            full_path=full_path,
            objects=objects,
            names_colors=names_colors,
            bboxes_on=bboxes_on,
            labels_on=labels_on,
            masks_on=masks_on,
            ignore=ignore,
            width=width,
            alpha=alpha,
            label_size=label_size,
        )

        # Prepare PIL image for Tkinter
        img = self.current_composed_image
        w, h = img.size
        img = ImageTk.PhotoImage(img)

        # Set image as current
        self.image_panel.create_image(0, 0, image=img)
        self.image_panel.image = img
        self.image_panel.reset(canvwidth=w, canvheight=h)

        # Update statusbar vars
        self.file_count_status.set(
            f"{str(self.data.images.n + 1)}/{self.data.images.max}"
        )
        self.file_name_status.set(f"{self.data.current_image[-1]}")
        self.description_status.set(
            f"{self.data.instances.get('info', {}).get('description', '')}"
        )
        self.nobjects_status.set(
            f"objects: {len(self.current_img_obj_categories)}"
        )
        self.ncategories_status.set(
            f"categories: {len(self.current_img_categories)}"
        )

        # Update Objects panel
        self.update_category_box()
        self.update_object_box()

    def exit(self, event=None):
        print_info("Exiting...")
        self.root.quit()

    def next_img(self, event=None):
        self.data.next_image()
        self.set_locals()
        self.selected_cats = None
        self.selected_objs = None
        self.update_img(local=False)

    def prev_img(self, event=None):
        self.data.previous_image()
        self.set_locals()
        self.selected_cats = None
        self.selected_objs = None
        self.update_img(local=False)

    def save_image(self, event=None):
        """Saves composed image as png file."""
        # Initial (original) file name
        initialfile = self.data.current_image[-1].split(".")[0]
        filetypes = (("png files", "*.png"), ("all files", "*.*"))
        # By default save as png file
        defaultextension = ".png"
        file = filedialog.asksaveasfilename(
            initialfile=initialfile,
            filetypes=filetypes,
            defaultextension=defaultextension,
        )
        # If not canceled:
        if file:
            self.current_composed_image.save(file)

    def menu_view_bboxes(self):
        self.bboxes_on_local = self.bboxes_on_global.get()
        self.bbox_slider_status_update()
        self.update_img()

    def menu_view_labels(self):
        self.labels_on_local = self.labels_on_global.get()
        self.label_slider_status_update()
        self.update_img()

    def menu_view_masks(self):
        self.masks_on_local = self.masks_on_global.get()
        self.masks_slider_status_update()
        self.update_img()

    def menu_view_coloring(self):
        self.coloring_on_local = self.coloring_on_global.get()
        self.update_img()

    def toggle_bboxes(self, event=None):
        self.bboxes_on_local = not self.bboxes_on_local
        self.bbox_slider_status_update()
        self.update_img()

    def toggle_labels(self, event=None):
        self.labels_on_local = not self.labels_on_local
        self.label_slider_status_update()
        self.update_img()

    def toggle_masks(self, event=None):
        self.masks_on_local = not self.masks_on_local
        self.update_img()

    def toggle_all(self, event=None):
        # Toggle only when focused on image
        if event.widget.focus_get() is self.objects_panel.category_box:
            return
        if event.widget.focus_get() is self.objects_panel.object_box:
            return
        # What to toggle
        var_list = [
            self.bboxes_on_local,
            self.labels_on_local,
            self.masks_on_local,
        ]
        # if any is on, turn them off
        if True in set(var_list):
            self.bboxes_on_local = False
            self.labels_on_local = False
            self.masks_on_local = False
        # if all is off, turn them on
        else:
            self.bboxes_on_local = True
            self.labels_on_local = True
            self.masks_on_local = True

        # Update sliders
        self.update_sliders_state()
        # Update image with updated vars
        self.update_img()

    def update_category_box(self):
        ids = self.current_img_categories
        names = [self.data.categories[i][0] for i in ids]
        self.category_box_content.set(
            [" ".join([str(i), str(n)]) for i, n in zip(ids, names)]
        )
        self.objects_panel.category_box.selection_clear(0, tk.END)
        if self.selected_cats is not None:
            for i in self.selected_cats:
                self.objects_panel.category_box.select_set(i)
        else:
            self.objects_panel.category_box.select_set(0, tk.END)

    def select_category(self, event):
        # Get selection from user
        selected_ids = self.objects_panel.category_box.curselection()
        # Set selected_cats
        self.selected_cats = selected_ids
        # Set selected_objs
        selected_objs = []
        for ci in self.selected_cats:
            for i, o in enumerate(self.current_img_obj_categories):
                if self.current_img_categories[ci] == o:
                    selected_objs.append(i)
        self.selected_objs = selected_objs
        self.update_img()

    def update_object_box(self):
        ids = self.current_img_obj_categories
        names = [self.data.categories[i][0] for i in ids]
        self.object_box_content.set(
            [" ".join([str(i), str(n)]) for i, n in enumerate(names)]
        )
        self.objects_panel.object_box.selection_clear(0, tk.END)
        if self.selected_objs is not None:
            for i in self.selected_objs:
                self.objects_panel.object_box.select_set(i)
        else:
            self.objects_panel.object_box.select_set(0, tk.END)

    def select_object(self, event):
        # Get selection from user
        selected_ids = self.objects_panel.object_box.curselection()
        # Set selected_cats
        self.selected_objs = selected_ids
        # Set selected_objs
        selected_cats = []
        for oi in self.selected_objs:
            for i, c in enumerate(self.current_img_categories):
                if self.current_img_obj_categories[oi] == c:
                    selected_cats.append(i)
        self.selected_cats = selected_cats
        self.update_img()

    def update_sliders_state(self):
        self.bbox_slider_status_update()
        self.label_slider_status_update()
        self.masks_slider_status_update()

    def bbox_slider_status_update(self):
        self.sliders.bbox_slider.configure(
            state=tk.NORMAL if self.bboxes_on_local else tk.DISABLED
        )

    def label_slider_status_update(self):
        self.sliders.label_slider.configure(
            state=tk.NORMAL if self.labels_on_local else tk.DISABLED
        )

    def masks_slider_status_update(self):
        self.sliders.mask_slider.configure(
            state=tk.NORMAL if self.masks_on_local else tk.DISABLED
        )

    def bind_events(self):
        """Binds events."""
        # Navigation
        self.root.bind("<Left>", self.prev_img)
        self.root.bind("<k>", self.prev_img)
        self.root.bind("<Right>", self.next_img)
        self.root.bind("<j>", self.next_img)
        self.root.bind("<Control-q>", self.exit)
        self.root.bind("<Control-w>", self.exit)

        # Files
        self.root.bind("<Control-s>", self.save_image)

        # View Toggles
        self.root.bind("<b>", self.toggle_bboxes)
        self.root.bind("<Control-b>", self.toggle_bboxes)
        self.root.bind("<l>", self.toggle_labels)
        self.root.bind("<Control-l>", self.toggle_labels)
        self.root.bind("<m>", self.toggle_masks)
        self.root.bind("<Control-m>", self.toggle_masks)
        self.root.bind("<space>", self.toggle_all)

        # Objects Panel
        self.objects_panel.category_box.bind(
            "<<ListboxSelect>>", self.select_category
        )
        self.objects_panel.object_box.bind(
            "<<ListboxSelect>>", self.select_object
        )
        self.image_panel.bind(
            "<Button-1>", lambda e: self.image_panel.focus_set()
        )


def print_info(message: str):
    logging.info(message)


SHARD_ANNOTATIONS = "coco_annotations.json"
SPLIT_ANNOTATIONS = "_annotations.coco.json"
YOLO_DATA_FILE = "data.yaml"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def yolo_split_to_coco(yolo_root: Path, images_subdir: str, names) -> dict:
    """Convert one split of a YOLO dataset into COCO annotations.

    Labels are read from the labels directory that mirrors the images
    directory (the last "images" path component replaced by "labels").
    Segmentation labels (class followed by polygon coordinates) become
    polygon segmentations with their bounding box; detection labels (class,
    center x, center y, width, height) become boxes only. Images without a
    label file have no annotations.

    Args:
        yolo_root: Root of the YOLO dataset, which holds data.yaml.
        images_subdir: Images directory of the split, relative to yolo_root,
            for example "images/train".
        names: Class names from data.yaml, as a list or a dict keyed by
            class index.

    Returns:
        COCO annotations whose image file names are relative to yolo_root.
        Category IDs are the YOLO class indices.
    """
    images_dir = yolo_root / images_subdir
    parts = list(Path(images_subdir).parts)
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    labels_dir = yolo_root.joinpath(*parts)

    images = []
    annotations = []
    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    for image_id, image_path in enumerate(image_paths):
        with Image.open(image_path) as image:
            width, height = image.size
        images.append({
            "id": image_id,
            "file_name": image_path.relative_to(yolo_root).as_posix(),
            "width": width,
            "height": height,
        })
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if not values:
                continue
            coords = np.asarray(values[1:], dtype=np.float64)
            if len(coords) == 4:
                center_x, center_y, box_w, box_h = coords * [width, height] * 2
                bbox = [center_x - box_w / 2, center_y - box_h / 2, box_w, box_h]
                segmentation = []
            else:
                polygon = coords.reshape(-1, 2) * [width, height]
                x_min, y_min = polygon.min(axis=0)
                x_max, y_max = polygon.max(axis=0)
                bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
                segmentation = [polygon.flatten().tolist()]
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": int(values[0]),
                "bbox": [float(v) for v in bbox],
                "area": float(bbox[2] * bbox[3]),
                "iscrowd": 0,
                "segmentation": segmentation,
            })

    class_names = names.items() if isinstance(names, dict) else enumerate(names)
    return {
        "info": {"description": f"YOLO {images_subdir}"},
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": int(class_id), "name": str(name)}
            for class_id, name in class_names
        ],
    }


def load_coco_groups(dataset_dir: Path) -> tuple[Path, dict[str, dict]]:
    """Load a COCO or YOLO dataset as COCO annotations per split or shard.

    Accepted directories:

    - a single COCO shard (coco_annotations.json with an images directory),
    - a split of a COCO export (_annotations.coco.json),
    - a split of a YOLO export (images/<split> or labels/<split> below the
      directory that holds data.yaml),
    - a full YOLO export (data.yaml); its train, val and test entries are
      the splits,
    - a directory whose sub-directories are COCO shards or COCO splits,
      such as the shards directory or a full COCO export.

    Args:
        dataset_dir: The dataset, split or shard directory.

    Returns:
        The directory the image file names are relative to, and the COCO
        annotations of every split or shard, keyed by its name.

    Raises:
        FileNotFoundError: If dataset_dir holds none of these layouts.
    """
    if (dataset_dir / SHARD_ANNOTATIONS).is_file():
        return dataset_dir, {
            dataset_dir.name: load_annotations(dataset_dir / SHARD_ANNOTATIONS)
        }
    if (dataset_dir / SPLIT_ANNOTATIONS).is_file():
        return dataset_dir, {
            dataset_dir.name: load_annotations(dataset_dir / SPLIT_ANNOTATIONS)
        }
    yolo_root = dataset_dir.parent.parent
    if (
        dataset_dir.parent.name in ("images", "labels")
        and (yolo_root / YOLO_DATA_FILE).is_file()
    ):
        names = yaml.safe_load(
            (yolo_root / YOLO_DATA_FILE).read_text(encoding="utf-8")
        )["names"]
        return yolo_root, {
            dataset_dir.name: yolo_split_to_coco(
                yolo_root, f"images/{dataset_dir.name}", names
            )
        }
    if (dataset_dir / YOLO_DATA_FILE).is_file():
        data = yaml.safe_load(
            (dataset_dir / YOLO_DATA_FILE).read_text(encoding="utf-8")
        )
        groups = {
            split: yolo_split_to_coco(dataset_dir, data[split], data["names"])
            for split in ("train", "val", "test")
            if data.get(split) and (dataset_dir / data[split]).is_dir()
        }
        if groups:
            return dataset_dir, groups

    groups = {}
    for child in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        for annotations_name in (SPLIT_ANNOTATIONS, SHARD_ANNOTATIONS):
            if (child / annotations_name).is_file():
                coco = load_annotations(child / annotations_name)
                for image in coco["images"]:
                    image["file_name"] = f"{child.name}/{image['file_name']}"
                groups[child.name] = coco
                break
    if not groups:
        raise FileNotFoundError(
            f"No COCO or YOLO dataset in {dataset_dir}. Expected "
            f"{SHARD_ANNOTATIONS} (shard), {SPLIT_ANNOTATIONS} (COCO split), "
            f"{YOLO_DATA_FILE} (YOLO export), images/<split> of a YOLO export, "
            f"or sub-directories with shards or COCO splits."
        )
    return dataset_dir, groups


def combine_coco_groups(groups: dict[str, dict]) -> dict:
    """Combine COCO annotations of several splits or shards into one.

    Image and annotation IDs are renumbered, since each split or shard may
    use the same IDs. Categories are the union of all categories by ID.

    Args:
        groups: COCO annotations keyed by split or shard name, with image
            file names relative to the same directory.

    Returns:
        The combined COCO annotations.
    """
    combined = {"info": {}, "images": [], "annotations": [], "categories": []}
    categories = {}
    for coco in groups.values():
        image_ids = {}
        for image in coco["images"]:
            image_ids[image["id"]] = len(combined["images"])
            combined["images"].append({**image, "id": image_ids[image["id"]]})
        for annotation in coco["annotations"]:
            combined["annotations"].append({
                **annotation,
                "id": len(combined["annotations"]) + 1,
                "image_id": image_ids[annotation["image_id"]],
            })
        for category in coco["categories"]:
            categories.setdefault(category["id"], category)
    combined["categories"] = [categories[i] for i in sorted(categories)]
    return combined


def view_coco(dataset_dir: str | os.PathLike, *, title: str = "COCO Viewer"):
    """
    Launch the viewer for a COCO or YOLO dataset, split or shard directory.

    The accepted directories are listed in :func:`load_coco_groups`. The
    viewer opens with all images. When the directory holds several splits
    or shards, a selector restricts the view to one of them.

    Parameters
    ----------
    dataset_dir:
        The dataset, split or shard directory.
    title:
        Window title.

    Raises
    ------
    FileNotFoundError
        If the directory holds no COCO or YOLO dataset.
    """
    base_dir, groups = load_coco_groups(
        Path(dataset_dir).expanduser().resolve()
    )

    root = tk.Tk()
    root.title(title)
    selector_frame = None

    def show(instances: dict) -> None:
        for widget in root.winfo_children():
            if widget is not selector_frame:
                widget.destroy()
        data = Data(base_dir, instances)
        statusbar = StatusBar(root)
        sliders = SlidersBar(root)
        objects_panel = ObjectsPanel(root)
        menu = Menu(root)
        image_panel = ImagePanel(root)
        Controller(
            data, root, image_panel, statusbar, menu, objects_panel, sliders
        )

    combined = combine_coco_groups(groups)
    if len(groups) > 1:
        all_label = f"All ({len(groups)} splits/shards)"
        selector_frame = ttk.Frame(root)
        selector_frame.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(selector_frame, text="Show:").pack(side=tk.LEFT, padx=4)
        group_var = tk.StringVar(value=all_label)
        combo = ttk.Combobox(
            selector_frame,
            textvariable=group_var,
            values=[all_label, *groups],
            state="readonly",
            width=60,
        )
        combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: show(groups.get(group_var.get(), combined)),
        )
    show(combined)

    root.mainloop()


def main():
    print_info("Starting...")
    args = parser.parse_args()

    if not args.dataset:
        root = tk.Tk()
        root.title("COCO Viewer")
        root.geometry("300x150")
        messagebox.showwarning(
            "Warning!", "Nothing to show.\nPlease specify a dataset directory!"
        )
        root.destroy()
        return

    dataset_dir = Path(args.dataset).expanduser().resolve()
    try:
        view_coco(dataset_dir, title=f"Dataset Viewer - {dataset_dir.name}")
    except FileNotFoundError as e:
        root = tk.Tk()
        root.title("Dataset Viewer")
        root.geometry("420x180")
        messagebox.showerror("Error!", str(e))
        root.destroy()


if __name__ == "__main__":
    main()
