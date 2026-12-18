# LensMind 测试计划与用例清单

## 1. 测试目标

验证摄影风格评测与人像多任务数据基础是否满足以下质量要求：

- 输入数据经过明确校验，非法标签、重复路径和越界路径不会进入评测。
- 单张图片推理失败不会中断整批任务，也不会被静默删除。
- Accuracy、Macro-F1、Top-3、覆盖率和混淆矩阵采用一致、可复核的口径。
- 每次报告保留预测明细、Badcase、实验配置和可视化结果。
- SQLite 写入支持数据版本、预测状态、实验记录和重复写入更新。

当前自动化测试使用临时目录和合成数据，验证的是**评测与数据链路的正确性**，不代表真实写真集上的模型效果。

## 2. 测试环境与命令

项目目标环境为 Python 3.11。安装基础与测试依赖后，在仓库根目录执行：

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
```

推送和 Pull Request 会触发 `.github/workflows/tests.yml`，在干净的 Ubuntu／Python 3.11 环境重新安装依赖并执行同一套测试。

## 3. 自动化用例分布

| 测试模块 | 数量 | 主要覆盖范围 |
| --- | ---: | --- |
| `tests/test_evaluation.py` | 23 | 标注读取、策略对比、失败保留、指标口径、报告输出 |
| `tests/test_annotation_template.py` | 3 | 图片递归扫描、排序、覆盖保护、空目录异常 |
| `tests/test_portrait_annotations.py` | 9 | 人像标注同步、人工字段保留、数据泄漏和字段合法性 |
| `tests/test_portrait_repository.py` | 5 | 表结构兼容、Upsert、预测失败、实验配置与指标持久化 |
| `tests/test_styles.py` | 5 | 提示词版本注册、未知版本拒绝与命令行参数 |
| `tests/test_portrait_attribute_evaluation.py` | 8 | 默认配置、场景提示词、裁剪框、Top-k 与多标签指标 |
| **合计** | **53** | 全部使用 unittest，可由 CI 重复执行 |

## 4. 代表性测试用例

| 用例标识 | 场景 | 预期结果 | 自动化位置 |
| --- | --- | --- | --- |
| LM-DATA-001 | 标注 CSV 缺少必要字段 | 抛出明确错误，指出缺失字段 | `test_load_annotations_rejects_missing_columns` |
| LM-DATA-002 | 标签为空或不在八类标签中 | 拒绝进入评测，不自动猜测标签 | `test_load_annotations_rejects_blank_label`／`unknown_label` |
| LM-DATA-003 | 同一路径重复出现 | 指出重复行和首次出现行 | `test_load_annotations_rejects_duplicate_path` |
| LM-DATA-004 | 路径包含 `..` 或图片不存在 | 阻止越界访问或报告文件缺失 | `test_load_annotations_rejects_parent_traversal`／`missing_image` |
| LM-DATA-005 | 同一拍摄组被分到 dev 和 test | 拒绝潜在数据泄漏 | `test_load_rejects_shoot_group_split_leakage` |
| LM-EVAL-001 | 同一图片运行 single／multi | 两种策略都留下独立预测记录 | `test_run_evaluation_compares_both_strategies` |
| LM-EVAL-002 | 单图推理抛出异常 | 保留错误记录，批次继续，状态为失败 | `test_run_evaluation_retains_inference_failure` |
| LM-EVAL-003 | 模型返回不足 3 类 | 转为该样本错误，不计算伪 Top-3 | `test_run_evaluation_converts_invalid_ranking_to_error` |
| LM-METRIC-001 | 失败样本参与指标计算 | 失败计为未命中，Coverage 下降，分母不缩小 | `test_failed_samples_count_as_misses_not_silently_dropped` |
| LM-METRIC-002 | 真值只出现在 Top-3 | Top-3 命中增加，Top-1 不增加 | `test_top3_hit_does_not_count_as_top1_correct` |
| LM-METRIC-003 | 类别样本不均衡 | 输出逐类指标并按有真实样本的类别计算 Macro-F1 | `test_macro_f1_and_per_class_recall` |
| LM-REPORT-001 | 保存一次双策略实验 | 生成指标、配置、预测、Badcase、混淆矩阵和对比图 | `test_save_reports_writes_metrics_predictions_badcases_and_images` |
| LM-DB-001 | 重复保存同一图片标注 | 更新原有记录，不产生重复主键 | `test_save_annotations_is_upsert` |
| LM-DB-002 | 同一图片保存成功与失败预测 | 两种任务状态和错误原因均可查询 | `test_save_prediction_and_failure` |
| LM-DB-003 | 保存实验运行 | 配置 JSON 与指标 JSON 完整写入 `evaluation_runs` | `test_save_evaluation_run_stores_config_and_metrics` |

完整断言以 `tests/` 中的代码为准，文档不替代可执行测试。

## 5. 缺陷处理与回归要求

1. **发现**：从自动化测试、应用操作或 `badcases.csv` 记录问题。
2. **分类**：区分数据、标注、模型和工程异常，记录数据版本、模型版本与提示词版本。
3. **复现**：保留最小输入、执行命令、预期结果、实际结果和错误日志。
4. **修复**：限定修改范围，不通过删除困难样本或改变指标分母掩盖问题。
5. **补测**：每个已修复的代码缺陷增加或更新对应自动化用例。
6. **复验**：重新运行全部 53 项或更多测试，并在 `docs/REGRESSION_REPORT.md` 记录真实结果。

## 6. 发布验收标准

### 代码与数据链路

- 全部自动化测试通过，命令退出码为 0。
- 新增或修改逻辑具有相应测试，失败路径至少有一个用例。
- 不提交个人照片、照片拼图、真实标注 CSV、数据库或模型权重。
- 报告中的指标可由预测明细和实验配置重新计算。

### 真实写真实验（后续单独验收）

- 100 张左右写真完成去重、标注、复核及 dev／test 划分。
- 实际加载 CLIP 并运行 `scripts/evaluate.py`，而非使用合成测试替代模型推理。
- 检查 `metrics.json`、`predictions.csv`、`badcases.csv` 和图片报告是否齐全。
- 真实模型指标、耗时和效率结论只在实际测量后填写。
