"""同步人像写真图片与多任务标注表，保留已有人工标注。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lensmind.portrait_annotations import sync_portrait_annotation_template  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=Path("data/portrait_images"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations/portrait_labels.csv"))
    parser.add_argument(
        "--prune",
        action="store_true",
        help="删除图片已不存在的标注行；执行前请备份，默认保留失效行防止误删。",
    )
    args = parser.parse_args()
    try:
        summary = sync_portrait_annotation_template(args.image_dir, args.output, args.prune)
    except (OSError, ValueError) as exc:
        print(f"[错误] {exc}")
        return 2
    print(
        f"[完成] 新增 {summary.added} 行，保留 {summary.kept} 行，"
        f"移除 {summary.removed} 行，共 {summary.total} 行。"
    )
    print(f"标注表：{args.output.resolve()}")
    print("请填写 shoot_group；同一拍摄组必须全部划入 dev 或全部划入 test。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
