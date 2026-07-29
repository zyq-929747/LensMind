"""应用健康检查。"""

import importlib.util
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from lensmind.config import AppConfig


@dataclass(frozen=True, slots=True)
class HealthItem:
    """一项可展示的健康检查结果。"""

    item: str
    status: str
    detail: str


def _directory_health(label: str, path: Path) -> HealthItem:
    """检查运行目录是否存在且为目录。"""

    if not path.exists():
        return HealthItem(label, "异常", f"目录不存在：{path}")
    if not path.is_dir():
        return HealthItem(label, "异常", f"路径不是目录：{path}")
    return HealthItem(label, "正常", str(path))


def _module_health(label: str, module_name: str) -> HealthItem:
    """轻量检查模块是否已安装，不在页面启动时加载大型模型。"""

    if importlib.util.find_spec(module_name) is None:
        return HealthItem(label, "异常", f"缺少 Python 模块：{module_name}")
    return HealthItem(label, "正常", f"已安装模块：{module_name}")


def collect_health(config: AppConfig) -> list[HealthItem]:
    """收集解释器、SQLite 和运行目录状态，供页面统一展示。"""

    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    python_status = "正常" if sys.version_info[:2] == (3, 11) else "警告"
    python_detail = f"Python {version}（要求 3.11.x）"

    return [
        HealthItem("Python 解释器", python_status, python_detail),
        HealthItem("SQLite", "正常", f"SQLite {sqlite3.sqlite_version}"),
        _module_health("PyTorch", "torch"),
        _module_health("OpenAI CLIP", "clip"),
        _directory_health("图片目录", config.image_dir),
        _directory_health("数据库目录", config.database_dir),
    ]
