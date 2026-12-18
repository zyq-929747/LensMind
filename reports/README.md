# LensMind 评测报告

本目录保存真实运行 `scripts/evaluate.py` 后生成的实验产物。当前仓库不预填任何模型指标，只有完成人工标注并实际运行模型后才会生成结果。

每次实验建议输出到独立目录，例如：

```text
reports/clip_eval_dev/
├── metrics.json                 # 两种提示词策略的指标及差值
├── experiment_config.json       # 数据切片、模型、设备、随机种子等配置
├── predictions.csv              # 每张图片的完整排序、分数、耗时与错误
├── badcases.csv                 # Top-1 错误及推理失败样本
├── confusion_matrix_single.csv  # 单提示词混淆矩阵
├── confusion_matrix_multi.csv   # 多提示词混淆矩阵
├── confusion_matrices.png       # 混淆矩阵对比图
└── metrics_comparison.png       # Accuracy、Macro-F1、Top-3 对比图
```

指标口径：

- Top-1 Accuracy 和 Top-3 命中率的分母均为选中的全部样本数，推理失败计为未命中。
- Macro-F1 对当前切片中有真实样本的类别等权平均。
- 混淆矩阵只包含成功返回 Top-1 的样本；失败数单独报告，不会被静默删除。
- 延迟只统计成功推理样本，并报告均值、P50 和 P95。
- 当前数据只用于零样本分类评测，不使用 FID 等生成图像指标。

人像属性评测由 `scripts/evaluate_portrait_attributes.py` 生成，默认输出到 `reports/portrait_attributes_eval_dev_v2/`，包含 `metrics.json`、`experiment_config.json`、`predictions.csv` 和 `badcases.csv`。场景报告 Accuracy、Macro-F1 与 Top-3；服装类型和颜色报告 Top-1／Top-2 的 Micro-F1、Macro-F1、完全匹配率及逐标签统计。Top-k 未做阈值校准，所有真实生成目录均默认忽略，不上传私人写真、标注或逐张预测。
