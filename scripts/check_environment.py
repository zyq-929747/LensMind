"""检查 LensMind 运行环境，并可选择预加载 CLIP 模型。"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


REQUIRED_MODULES = (
    "streamlit",
    "PIL",
    "cv2",
    "pandas",
    "plotly",
    "sklearn",
    "torch",
    "torchvision",
    "clip",
    "lensmind",
)


def check_python_version() -> None:
    """确保解释器为项目固定的 Python 3.11。"""

    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"当前为 Python {version}，LensMind 要求 Python 3.11.x。")
    print(f"[正常] Python {version}")
    print(f"[正常] 解释器：{sys.executable}")


def check_modules() -> None:
    """逐项导入关键依赖，明确指出缺少或损坏的模块。"""

    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            raise RuntimeError(f"依赖 {module_name} 无法导入：{exc}") from exc
        print(f"[正常] 模块：{module_name}")


def check_runtime_directories() -> None:
    """确认图片目录和数据库目录可以创建。"""

    from lensmind.config import ensure_runtime_directories, load_config

    config = load_config()
    ensure_runtime_directories(config)
    print(f"[正常] 图片目录：{config.image_dir}")
    print(f"[正常] 数据库目录：{config.database_dir}")


def check_model(load_model: bool) -> None:
    """报告 PyTorch 设备；按需加载模型并预下载权重。"""

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[正常] PyTorch {torch.__version__}，推理设备：{device.upper()}")
    if not load_model:
        return

    from lensmind.clip_service import load_clip_classifier

    print("[进行中] 正在加载 CLIP ViT-B/32；首次运行会下载约 354 MB 权重……")
    classifier = load_clip_classifier()
    print(f"[正常] CLIP {classifier.model_name} 已加载，设备：{classifier.device.upper()}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="检查 LensMind 运行环境")
    parser.add_argument(
        "--load-model",
        action="store_true",
        help="加载 CLIP 并在缺少时下载模型权重",
    )
    return parser.parse_args()


def main() -> int:
    """执行完整检查，成功返回 0，失败返回 1。"""

    args = parse_args()
    try:
        check_python_version()
        check_modules()
        check_runtime_directories()
        check_model(args.load_model)
    except Exception as exc:
        print(f"[失败] LensMind 环境检查未通过：{exc}", file=sys.stderr)
        return 1
    print("[完成] LensMind 环境检查全部通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

