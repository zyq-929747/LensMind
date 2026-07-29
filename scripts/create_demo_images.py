"""生成不含个人数据的 LensMind 演示图片。"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def _vertical_gradient(
    size: tuple[int, int],
    top: tuple[int, int, int],
    bottom: tuple[int, int, int],
) -> Image.Image:
    """生成指定上下颜色的 RGB 垂直渐变。"""

    width, height = size
    image = Image.new("RGB", size)
    pixels = image.load()
    for y in range(height):
        ratio = y / max(height - 1, 1)
        color = tuple(int(top[channel] * (1 - ratio) + bottom[channel] * ratio) for channel in range(3))
        for x in range(width):
            pixels[x, y] = color
    return image


def create_demo_images(output_dir: Path) -> list[Path]:
    """创建四张确定性的演示图，不覆盖目录中的其他照片。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    size = (640, 400)
    images: dict[str, Image.Image] = {}

    monochrome = _vertical_gradient(size, (235, 235, 235), (30, 30, 30))
    draw = ImageDraw.Draw(monochrome)
    draw.ellipse((210, 90, 430, 310), outline=(255, 255, 255), width=8)
    images["demo_monochrome.jpg"] = monochrome

    vintage = _vertical_gradient(size, (224, 190, 125), (86, 57, 43))
    draw = ImageDraw.Draw(vintage)
    draw.rectangle((90, 85, 550, 315), outline=(246, 218, 164), width=10)
    images["demo_vintage.jpg"] = vintage

    cinematic = _vertical_gradient(size, (9, 24, 45), (15, 91, 105))
    draw = ImageDraw.Draw(cinematic)
    draw.polygon([(0, 330), (220, 205), (420, 280), (640, 145), (640, 400), (0, 400)], fill=(12, 16, 25))
    images["demo_cinematic.jpg"] = cinematic

    vibrant = _vertical_gradient(size, (255, 72, 96), (44, 75, 255))
    draw = ImageDraw.Draw(vibrant)
    draw.ellipse((70, 70, 300, 300), fill=(255, 211, 42))
    draw.rectangle((350, 95, 570, 315), fill=(27, 230, 166))
    images["demo_vibrant.jpg"] = vibrant

    created_paths = []
    for file_name, image in images.items():
        image_path = output_dir / file_name
        image.save(image_path, format="JPEG", quality=92)
        created_paths.append(image_path)
    return created_paths


def parse_args() -> argparse.Namespace:
    """解析可选输出目录。"""

    parser = argparse.ArgumentParser(description="生成 LensMind 演示图片")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/images/demo"),
        help="演示图片输出目录",
    )
    return parser.parse_args()


def main() -> int:
    """生成演示图片并逐项输出路径。"""

    args = parse_args()
    created_paths = create_demo_images(args.output.resolve())
    for image_path in created_paths:
        print(f"[已生成] {image_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

