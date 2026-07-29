"""LensMind 路径与运行配置。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AppConfig:
    """保存应用运行时使用的关键路径。"""

    project_root: Path
    image_dir: Path
    database_dir: Path
    database_path: Path


def load_config(project_root: Path | None = None) -> AppConfig:
    """根据项目根目录构造配置，不在导入模块时创建文件。"""

    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    database_dir = root / "data" / "database"
    return AppConfig(
        project_root=root,
        image_dir=root / "data" / "images",
        database_dir=database_dir,
        database_path=database_dir / "lensmind.db",
    )


def ensure_runtime_directories(config: AppConfig) -> None:
    """创建应用所需目录，并将底层异常转换为清晰的中文错误。"""

    try:
        config.image_dir.mkdir(parents=True, exist_ok=True)
        config.database_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"无法创建 LensMind 运行目录：{exc}") from exc

