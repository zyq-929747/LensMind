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

# V2 针对首轮 Badcase 强化类别边界：复古=胶片、暗调=低亮度、
# 高饱和=色彩强度；同时避免用泛化的“真实照片”描述纪实类。
STYLE_PROMPTS_V2: dict[str, tuple[str, ...]] = {
    "黑白": (
        "a black and white portrait photograph without color",
        "a monochrome portrait with grayscale tones",
        "a grayscale fine art portrait photograph",
    ),
    "复古": (
        "a vintage analog film portrait with faded colors and visible film grain",
        "a retro portrait photograph with nostalgic film color grading",
        "an old-fashioned film portrait with classic analog texture",
    ),
    "电影感": (
        "a cinematic portrait with movie-like color grading and dramatic lighting",
        "a cinematic film still with strong atmosphere and cinematic contrast",
        "a movie-style portrait with directional light and a storytelling mood",
    ),
    "极简": (
        "a minimalist portrait with large negative space and an uncluttered background",
        "a minimal photograph with simple geometry and very few visual elements",
        "a clean minimalist portrait with restrained composition and empty space",
    ),
    "清新明亮": (
        "a bright high-key portrait with soft light, light tones, and a fresh atmosphere",
        "an airy luminous portrait with bright exposure and gentle natural colors",
        "a fresh cheerful portrait photograph with soft bright lighting",
    ),
    "暗调情绪": (
        "a low-key portrait with a dark background, deep shadows, and subdued brightness",
        "a dark moody photograph dominated by shadow tones and low brightness",
        "a somber emotional portrait with low-key lighting and dark tones",
    ),
    "高饱和": (
        "a photograph with intensely saturated vivid colors and strong color contrast",
        "a colorful portrait with bold saturated reds, blues, and greens",
        "a high-saturation photograph with punchy vivid color tones",
    ),
    "纪实": (
        "an unposed candid documentary photograph of an everyday real-life moment",
        "a spontaneous street photography image documenting real life",
        "a documentary photograph of an authentic moment rather than a styled portrait",
    ),
}

# V2.1 是消融实验：仅替换三个弱类，其余五类逐字保留 V1，隔离修改影响。
TARGETED_STYLE_LABELS = frozenset({"复古", "暗调情绪", "高饱和"})
STYLE_PROMPTS_V2_1: dict[str, tuple[str, ...]] = {
    label: STYLE_PROMPTS_V2[label] if label in TARGETED_STYLE_LABELS else STYLE_PROMPTS[label]
    for label in STYLE_PROMPTS
}

PROMPT_REGISTRY: dict[str, dict[str, tuple[str, ...]]] = {
    "styles-v1": STYLE_PROMPTS,
    "styles-v2": STYLE_PROMPTS_V2,
    "styles-v2.1": STYLE_PROMPTS_V2_1,
}


def get_style_prompts(prompt_version: str = PROMPT_VERSION) -> dict[str, tuple[str, ...]]:
    """按版本返回提示词，保留历史实验的固定标签顺序。"""

    try:
        return PROMPT_REGISTRY[prompt_version]
    except KeyError as exc:
        versions = "、".join(PROMPT_REGISTRY)
        raise ValueError(f"未知提示词版本：{prompt_version}；可选：{versions}") from exc

