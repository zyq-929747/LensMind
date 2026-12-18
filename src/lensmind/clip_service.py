"""OpenAI 官方 CLIP 的延迟加载、缓存和推理封装。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import streamlit as st
from PIL import Image

from lensmind.models import ClipAnalysis, StyleScore
from lensmind.styles import MODEL_NAME, PROMPT_VERSION, get_style_prompts


class ModelUnavailableError(RuntimeError):
    """表示 CLIP 依赖、模型权重或运行设备当前不可用。"""


class ClipClassifierProtocol(Protocol):
    """真实模型与测试假模型共同遵循的最小接口。"""

    model_name: str
    device: str

    def analyze(self, image_path: Path) -> ClipAnalysis:
        """分析单张图片并返回 embedding 与 Top-3。"""


class OpenAIClipClassifier:
    """封装 OpenAI CLIP 模型和预计算文本特征。"""

    def __init__(
        self,
        torch_module: Any,
        clip_module: Any,
        model: Any,
        preprocess: Any,
        device: str,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        """保存模型依赖，并按固定提示词版本预计算两种策略的文本向量。"""

        self._torch = torch_module
        self._clip = clip_module
        self._model = model
        self._preprocess = preprocess
        self.device = device
        self.model_name = MODEL_NAME
        self.prompt_version = prompt_version
        self._style_prompts = get_style_prompts(prompt_version)
        self._text_features_by_strategy = {
            strategy: self._build_text_features(strategy)
            for strategy in ("single", "multi")
        }

    def _build_text_features(self, prompt_strategy: str = "multi") -> Any:
        """single 使用每类首条提示词；multi 使用每类提示词均值并归一化。"""

        if prompt_strategy not in {"single", "multi"}:
            raise ValueError(f"不支持的提示词策略：{prompt_strategy}")
        style_features = []
        with self._torch.no_grad():
            for prompts in self._style_prompts.values():
                selected_prompts = prompts[:1] if prompt_strategy == "single" else prompts
                tokens = self._clip.tokenize(list(selected_prompts)).to(self.device)
                prompt_features = self._model.encode_text(tokens).float()
                prompt_features /= prompt_features.norm(dim=-1, keepdim=True)
                mean_feature = prompt_features.mean(dim=0, keepdim=True)
                mean_feature /= mean_feature.norm(dim=-1, keepdim=True)
                style_features.append(mean_feature)
        return self._torch.cat(style_features, dim=0)

    def _infer(
        self,
        image_path: Path,
        prompt_strategy: str,
    ) -> tuple[list[float], list[StyleScore]]:
        """共享图片编码与排序逻辑，保证页面和离线评测使用同一模型实现。"""

        try:
            text_features = self._text_features_by_strategy[prompt_strategy]
            with Image.open(image_path) as image:
                image_tensor = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            with self._torch.no_grad():
                image_features = self._model.encode_image(image_tensor).float()
                image_features /= image_features.norm(dim=-1, keepdim=True)
                scale = self._model.logit_scale.exp()
                probabilities = (scale * image_features @ text_features.T).softmax(dim=-1)[0]
            scores = probabilities.detach().cpu().tolist()
            embedding = image_features[0].detach().cpu().tolist()
        except Exception as exc:
            raise RuntimeError(f"CLIP 推理失败：{exc}") from exc

        ranked = sorted(
            (
                StyleScore(label=label, score=round(float(score) * 100.0, 2))
                for label, score in zip(self._style_prompts, scores, strict=True)
            ),
            key=lambda item: item.score,
            reverse=True,
        )
        return embedding, ranked

    def analyze(self, image_path: Path) -> ClipAnalysis:
        """保持原页面行为：使用多提示词均值并返回 embedding 与 Top-3。"""

        embedding, ranked = self._infer(image_path, "multi")
        return ClipAnalysis(embedding=tuple(embedding), top3=tuple(ranked[:3]))

    def rank(self, image_path: Path, prompt_strategy: str = "multi") -> tuple[StyleScore, ...]:
        """供离线评测使用，返回八类完整排序，避免只保存 Top-3 丢失信息。"""

        _, ranked = self._infer(image_path, prompt_strategy)
        return tuple(ranked)


@st.cache_resource(show_spinner=False)
def load_clip_classifier(model_name: str = MODEL_NAME) -> OpenAIClipClassifier:
    """加载并缓存官方 CLIP；页面刷新不会重复创建模型。"""

    if model_name != MODEL_NAME:
        raise ModelUnavailableError(f"不支持的 CLIP 模型：{model_name}")
    try:
        import clip  # type: ignore[import-not-found]
        import torch
    except ImportError as exc:
        raise ModelUnavailableError(
            "CLIP 模型依赖尚未安装。请在 lensmind 环境安装 PyTorch、torchvision 和 OpenAI CLIP。"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, preprocess = clip.load(model_name, device=device, jit=False)
        model.eval()
    except Exception as exc:
        raise ModelUnavailableError(
            f"无法加载 CLIP {model_name}（设备 {device}）：{exc}"
        ) from exc
    return OpenAIClipClassifier(torch, clip, model, preprocess, device)

