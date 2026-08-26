from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def page_number(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"Page image has no numeric suffix: {path}")
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create labelled contact sheets from rendered document pages.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--per-sheet", type=int, default=8)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=420)
    args = parser.parse_args()

    pages = sorted(args.input_dir.glob("page-*.png"), key=page_number)
    if not pages:
        raise FileNotFoundError(f"No page PNGs found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    font = ImageFont.load_default(size=24)
    rows = (args.per_sheet + args.columns - 1) // args.columns
    gap = 24
    label_height = 38

    for sheet_index, start in enumerate(range(0, len(pages), args.per_sheet), start=1):
        batch = pages[start : start + args.per_sheet]
        with Image.open(batch[0]) as sample:
            ratio = sample.height / sample.width
        thumb_height = round(args.thumb_width * ratio)
        width = gap + args.columns * (args.thumb_width + gap)
        height = gap + rows * (thumb_height + label_height + gap)
        sheet = Image.new("RGB", (width, height), "#D8DEE6")
        draw = ImageDraw.Draw(sheet)

        for slot, path in enumerate(batch):
            row, column = divmod(slot, args.columns)
            x = gap + column * (args.thumb_width + gap)
            y = gap + row * (thumb_height + label_height + gap)
            with Image.open(path) as page:
                page_rgb = page.convert("RGB")
                page_rgb.thumbnail((args.thumb_width, thumb_height), Image.Resampling.LANCZOS)
                sheet.paste(page_rgb, (x, y + label_height))
            draw.text((x, y), f"Page {page_number(path)}", font=font, fill="#111827")

        output = args.output_dir / f"contact-{sheet_index:02d}.png"
        sheet.save(output, optimize=True)

    print(f"Created {(len(pages) + args.per_sheet - 1) // args.per_sheet} contact sheets for {len(pages)} pages")


if __name__ == "__main__":
    main()
