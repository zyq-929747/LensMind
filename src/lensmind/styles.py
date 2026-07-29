"""LensMind 固定摄影风格与英文提示词。"""

MODEL_NAME = "ViT-B/32"
PROMPT_VERSION = "styles-v1"

STYLE_PROMPTS: dict[str, tuple[str, ...]] = {
    "黑白": (
        "a black and white photograph",
        "a monochrome fine art photo",
        "a grayscale photography work",
    ),
    "复古": (
        "a vintage style photograph",
        "a retro analog film photo",
        "an old-fashioned nostalgic photo",
    ),
    "电影感": (
        "a cinematic photograph",
        "a movie still with cinematic lighting",
        "a filmic photo with dramatic color grading",
    ),
    "极简": (
        "a minimalist photograph with simple composition",
        "a minimal photography work with negative space",
        "a clean and simple fine art photo",
    ),
    "清新明亮": (
        "a fresh and bright photograph",
        "an airy photo with soft natural light",
        "a clean luminous photography work",
    ),
    "暗调情绪": (
        "a dark and moody photograph",
        "a low-key emotional photo",
        "a somber atmospheric photography work",
    ),
    "高饱和": (
        "a vibrant highly saturated photograph",
        "a colorful photo with vivid colors",
        "a bold saturated photography work",
    ),
    "纪实": (
        "a documentary photograph",
        "a candid photojournalistic image",
        "a realistic observational photography work",
    ),
}

