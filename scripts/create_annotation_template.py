"""根据图片目录生成可直接用 Excel 填写的人工标注表。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def create_annotation_template(
    image_root: Path,
    output_path: Path,
    split: str = "dev",
    overwrite: bool = False,
) -> int:
    """为全部受支持图片生成空白标签；默认不覆盖已有标注。"""

    image_root = image_root.resolve()
    output_path = output_path.resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"图片目录不存在：{image_root}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"标注表已存在：{output_path}；如确认重建，请使用 --overwrite。")

    image_paths = sorted(
        (
            path
            for path in image_root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(image_root).as_posix().lower(),
    )
    if not image_paths:
        raise ValueError(f"图片目录中没有可标注图片：{image_root}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "label", "split", "reviewed", "notes"],
        )
        writer.writeheader()
        for image_path in image_paths:
            writer.writerow(
                {
                    "image_path": image_path.relative_to(image_root).as_posix(),
                    "label": "",
                    "split": split,
                    "reviewed": "no",
                    "notes": "",
                }
            )
    return len(image_paths)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=Path("data/images"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/annotations/labels.csv"),
    )
    parser.add_argument("--split", default="dev", help="新样本默认切片，建议 dev 或 test。")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有标注表（谨慎使用）。")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        count = create_annotation_template(
            args.image_dir,
            args.output,
            split=args.split,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
        print(f"[错误] {exc}")
        return 2
    print(f"[完成] 已为 {count} 张图片生成标注模板：{args.output.resolve()}")
    print("下一步：填写 label，复核后将 reviewed 改为 yes；请勿用 --overwrite 覆盖人工成果。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
