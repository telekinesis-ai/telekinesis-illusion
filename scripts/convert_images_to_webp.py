"""Convert images to optimized WebP files.

Accepts image files and directories. A directory contributes the image files
directly inside it (not its subdirectories). Each image is written as
<stem>.webp, next to the source or into --out-dir. Transparency is kept.
Source files are never overwritten.

Usage:
    python scripts/convert_images_to_webp.py <image_or_dir> [...] [options]

Examples:
    # Convert two screenshots next to the originals:
    python scripts/convert_images_to_webp.py shot_1.png shot_2.jpg

    # Convert a folder for the README, at most 1200 px wide:
    python scripts/convert_images_to_webp.py renders/ --out-dir images \
        --max-width 1200

    # Lossless output for diagrams with sharp text:
    python scripts/convert_images_to_webp.py diagram.png --lossless
"""

import argparse
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def convert_image_to_webp(
    source: Path,
    target: Path,
    quality: int,
    lossless: bool,
    max_width: int | None,
) -> None:
    """Write one image as WebP.

    Args:
        source: Image file to convert.
        target: WebP file to write. An existing file is overwritten.
        quality: Lossy quality from 0 to 100. With lossless output, it sets
            the compression effort instead.
        lossless: Whether to write lossless WebP.
        max_width: Width in pixels that wider images are downscaled to,
            keeping the aspect ratio. None keeps the original size.
    """
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        has_alpha = image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        )
        image = image.convert("RGBA" if has_alpha else "RGB")
        if max_width is not None and image.width > max_width:
            height = round(image.height * max_width / image.width)
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        image.save(
            target, "WEBP", quality=quality, lossless=lossless, method=6
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "inputs", nargs="+", type=Path,
        help="Image files and/or directories containing images.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output directory. Default: next to each source image.",
    )
    parser.add_argument(
        "--quality", type=int, default=80,
        help="WebP quality (0-100). Default: 80.",
    )
    parser.add_argument(
        "--lossless", action="store_true",
        help="Write lossless WebP, e.g. for diagrams and screenshots.",
    )
    parser.add_argument(
        "--max-width", type=int, default=None,
        help="Downscale wider images to this width in pixels.",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.quality <= 100:
        parser.error(f"--quality must be in 0-100, got {args.quality}.")

    sources: list[Path] = []
    for path in args.inputs:
        if path.is_dir():
            sources.extend(
                sorted(
                    p for p in path.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                )
            )
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            sources.append(path)
        else:
            parser.error(f"Not an image file or directory: {path}")
    if not sources:
        parser.error("No images found in the given inputs.")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    total_before = 0
    total_after = 0
    for source in sources:
        target = (args.out_dir or source.parent) / f"{source.stem}.webp"
        if target.resolve() == source.resolve():
            raise ValueError(
                f"Converting {source} would overwrite it; pass --out-dir."
            )
        convert_image_to_webp(
            source, target, args.quality, args.lossless, args.max_width
        )
        before = source.stat().st_size
        after = target.stat().st_size
        total_before += before
        total_after += after
        print(
            f"{source} -> {target}  {before / 1024:.0f} KB -> "
            f"{after / 1024:.0f} KB ({(after - before) / before:+.0%})"
        )

    print(
        f"Converted {len(sources)} image(s): {total_before / 1024:.0f} KB -> "
        f"{total_after / 1024:.0f} KB "
        f"({(total_after - total_before) / total_before:+.0%})"
    )


if __name__ == "__main__":
    main()
