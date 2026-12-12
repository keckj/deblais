# SPDX-License-Identifier: MIT OR Apache-2.0
"""Thumbnails of the example figures, for the cards of docs/examples.md.

Each thumbnail is cut out of the figure that its example writes, so run this
again after a figure of docs/examples/ changes:

    python tools/example_thumbnails.py

Needs Pillow.
"""

from pathlib import Path

from PIL import Image

FIGURES = Path(__file__).resolve().parent.parent / "docs" / "examples"
SIZE = (720, 480)

# Figure, then the boxes to cut, as fractions (left, top, right, bottom) of the figure.
# Several boxes are put side by side ("row") or one under the other ("column").
THUMBNAILS = {
    "morph": ("column", [(0, 0, 1, 0.2), (0, 0.4, 1, 0.6), (0, 0.8, 1, 1)]),  # t = 0, 1/2 and 1
    "color-transfer": ("row", [(0.084, 0.135, 0.248, 0.86), (0.752, 0.135, 0.916, 0.86)]),  # before, after
    "stippling": ("row", [(0.754, 0.1, 0.996, 0.686)]),  # after 12 transports
    "earthworks": ("row", [(0.371, 0.108, 0.69, 0.845)]),  # the haul of least price
    "registration": ("row", [(0.673, 0.152, 0.985, 0.746)]),  # the pose found with partial transport
    "particle-tracking": ("row", [(0.084, 0.067, 0.471, 0.896)]),  # the tracks
    "penalty-zoo": ("row", [(0.369, 0.07, 0.835, 0.849)]),  # total variation to Hellinger
    "growth-ceiling": ("row", [(0.333, 0.101, 0.619, 0.854)]),  # the cells read above one division
    "palette-range": ("row", [(0.498, 0.04, 0.726, 0.42)]),  # the photograph under the range
    "queue-anarchy": ("row", [(0.714, 0.034, 0.974, 0.448)]),  # the map of the optimum
    "bike-rebalancing": ("row", [(0.067, 0.069, 0.436, 0.891)]),  # the night's moves
    "free-boundaries": ("row", [(0.11, 0.21, 0.443, 0.75)]),  # the active regions
    "ride-dispatch": ("row", [(0.073, 0.069, 0.444, 0.891)]),  # the dispatch of largest margin
    "growth": ("row", [(0.371, 0.096, 0.662, 0.859)]),  # the growth read on the plan
    "markets": ("row", [(0.07, 0.075, 0.322, 0.883)]),  # the prices
    "newsvendor-map": ("row", [(0.392, 0.066, 0.64, 0.466)]),  # the shops after the loss
}


def thumbnail(name: str, layout: str, boxes: list) -> Image.Image:
    figure = Image.open(FIGURES / f"{name}.png").convert("RGB")
    width, height = figure.size
    parts = [
        figure.crop((round(l * width), round(t * height), round(r * width), round(b * height))) for l, t, r, b in boxes
    ]
    along = 0 if layout == "row" else 1
    extent = [max(p.size[0] for p in parts), max(p.size[1] for p in parts)]
    extent[along] = sum(p.size[along] for p in parts)
    sheet = Image.new("RGB", tuple(extent), "white")
    offset = 0
    for part in parts:
        sheet.paste(part, (offset, 0) if along == 0 else (0, offset))
        offset += part.size[along]
    # Fit in the frame of the cards, on a white ground like the figures.
    scale = min(SIZE[0] / sheet.width, SIZE[1] / sheet.height)
    sheet = sheet.resize((round(sheet.width * scale), round(sheet.height * scale)), Image.LANCZOS)
    out = Image.new("RGB", SIZE, "white")
    out.paste(sheet, ((SIZE[0] - sheet.width) // 2, (SIZE[1] - sheet.height) // 2))
    return out


def main() -> None:
    target = FIGURES / "thumbnails"
    target.mkdir(exist_ok=True)
    for name, (layout, boxes) in THUMBNAILS.items():
        thumbnail(name, layout, boxes).save(target / f"{name}.jpg", quality=88, optimize=True)
        print(target / f"{name}.jpg")


if __name__ == "__main__":
    main()
