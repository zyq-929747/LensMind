# LensMind

LensMind 是一个 Python 课程大作业：使用传统图像特征和预训练视觉模型，对摄影作品进行风格识别与辅助策展。

当前新增 **LensMind Portrait** 数据与评测基础：新写真放入 `data/portrait_images/`，使用 `data/annotations/portrait_labels.csv` 分任务标注。数据库支持数据版本、拍摄组、人工复核、模型预测、实验记录和人工选片结果。请先阅读 [人像标注规范](docs/PORTRAIT_ANNOTATION_GUIDE.md) 与 [评测方案](docs/PORTRAIT_EVALUATION_PLAN.md)。

当前版本已完成：

- JPEG、PNG 和 WebP 图片扫描。
- 图片尺寸、格式、EXIF 拍摄时间提取。
- 亮度、饱和度、对比度和暖冷色倾向分析。
- SQLite 持久化和基于 SHA-256 的增量缓存。
- OpenAI 官方 CLIP `ViT-B/32` 八类摄影风格识别与提示词版本化评测。
- 人像场景分类、服装类型与服装颜色的零样本属性评测，支持服装区域裁剪对照。
- Plotly 统计图、PCA 相似度投影、风格筛选画廊和 CSV 导出。

模型依赖或权重不可用时，传统图像特征功能仍可正常使用。

## 一、使用 VS Code 运行（推荐）

### 1. 前置软件

在 Windows 10/11 64 位电脑上安装：

- [Visual Studio Code](https://code.visualstudio.com/)
- Miniconda 或 Anaconda
- Git for Windows
- VS Code 的 Microsoft Python 扩展

首次安装 Python 依赖和 CLIP 权重需要网络。

### 2. 打开项目

如果拿到的是 `LensMind-Windows.zip`：

1. 右键压缩包，选择“全部解压”。
2. 不要在 ZIP 压缩包内部直接运行项目。
3. 在 VS Code 中选择“文件 → 打开文件夹”。
4. 选择解压后、能看到 `app.py` 的 LensMind 项目根目录。
5. 选择“终端 → 新建终端”，终端类型使用 PowerShell。

在终端执行：

```powershell
Get-Location
Get-ChildItem
```

预期结果：当前目录中能看到 `app.py`、`environment.yml`、`src`、`scripts` 和 `data` 等内容。

### 3. 首次安装

在 VS Code PowerShell 终端、项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

脚本会：

- 创建或更新独立 Conda 环境 `lensmind`。
- 固定使用 Python 3.11。
- 安装 LensMind 基础依赖、PyTorch 和 OpenAI CLIP。
- 首次需要时下载约 354 MB 的 CLIP `ViT-B/32` 权重。
- 安装结束后执行环境健康检查。

运行期间不要关闭终端。看到红色错误时，应保留完整输出，不要只截取最后一行。

### 4. Conda 未被 VS Code 识别

先执行：

```powershell
conda --version
```

如果提示“无法将 conda 识别为命令”，可使用以下任一方法。

方法 A（推荐）：打开 Anaconda Prompt，进入项目目录后从该终端启动 VS Code。

```cmd
cd /d D:\LensMind
code .
```

其中 `D:\LensMind` 应替换为实际解压目录。

方法 B：在 Anaconda Prompt 执行：

```cmd
conda init powershell
```

然后完全关闭并重新打开 VS Code。

### 5. 检查环境

安装完成后执行：

```powershell
conda run --no-capture-output -n lensmind python scripts\check_environment.py
```

预期最后显示：

```text
[完成] LensMind 环境检查全部通过。
```

`--no-capture-output` 用于实时显示程序输出，不应删除。

### 6. 选择 VS Code Python 解释器

1. 按 `Ctrl+Shift+P`。
2. 输入并选择 `Python: Select Interpreter`。
3. 选择路径中包含 `envs\lensmind\python.exe` 的解释器。

这一步用于 VS Code 代码补全、调试和测试。即使未手动激活环境，下面的 `conda run -n lensmind` 命令仍会明确使用正确环境。

### 7. 启动 LensMind

在 VS Code PowerShell 终端执行：

```powershell
conda run --no-capture-output -n lensmind python -m streamlit run app.py --server.headless=false --browser.gatherUsageStats=false
```

正常启动后，终端会持续运行并显示：

```text
Local URL: http://localhost:8501
```

浏览器如果没有自动打开，手动访问 <http://localhost:8501>。

> Streamlit 网站依赖这个终端中的 Python 进程。使用期间不要关闭终端；终端一旦关闭，网站就无法访问。

停止项目时，回到该终端按 `Ctrl+C`。

## 二、分析图片

1. 将 JPEG、PNG 或 WebP 照片放入 `data/images/`，允许使用子目录。
2. 启动项目后点击“扫描并分析图片”。
3. 需要风格分析时，点击“运行 CLIP 风格识别”。
4. 在“策展概览”查看风格分布、传统特征和 PCA 相似度。
5. 在“图片画廊”按 Top-1 风格筛选照片。
6. 在“数据与导出”下载 `lensmind_analysis.csv`。

结果保存在 `data/database/lensmind.db`。再次扫描未变图片时会读取缓存；损坏图片会记录独立错误，不会中断其他图片。

当前不支持 Sony ARW 等 RAW 格式。

## 三、人工标注与提示词对比实验

新增评测链路可比较每类首条提示词（`single`）和每类三条提示词均值（`multi`），并输出可复核的实验报告。

1. 阅读 [人工标注规范](docs/ANNOTATION_GUIDE.md)。
2. 打开 `data/annotations/labels.csv`，填写八类 `label`，复核后把 `reviewed` 改为 `yes`。
3. 新图片需要加入模板时执行以下命令；它会拒绝覆盖已有标注：

```powershell
conda run --no-capture-output -n lensmind python scripts/create_annotation_template.py --split dev
```

4. 在开发集上运行提示词对比：

```powershell
conda run --no-capture-output -n lensmind python scripts/evaluate.py --split dev --output-dir reports/clip_eval_dev
```

5. 冻结提示词后，在复核过的最终测试集上运行：

```powershell
conda run --no-capture-output -n lensmind python scripts/evaluate.py --split test --require-reviewed --output-dir reports/clip_eval_test
```

报告包含 `metrics.json`、`predictions.csv`、`badcases.csv`、两种策略的混淆矩阵和对比图。指标包括 Top-1 Accuracy、Macro-F1、Top-3 命中率、逐类精确率／召回率／F1，以及均值、P50 和 P95 推理耗时。推理失败会保留并计为未命中，同时报告覆盖率。

不要在未填写人工标注、未实际运行模型时引用任何准确率或提升百分比。

### 人像场景与服装属性评测

属性评测使用 `data/annotations/portrait_labels_grouped.csv` 中的 `scene`、`clothing_type`、`clothing_color` 和 `reviewed` 字段。默认配置为已通过开发集对照的 `scene-v2` 场景提示词与 `clothing-region` 服装区域裁剪：

```powershell
conda run --no-capture-output -n lensmind python scripts/evaluate_portrait_attributes.py --split dev --require-reviewed
```

原始基线仍可完整复现，且不会覆盖新报告：

```powershell
conda run --no-capture-output -n lensmind python scripts/evaluate_portrait_attributes.py --split dev --require-reviewed --scene-prompt-version scene-v1 --clothing-input full --output-dir reports/portrait_attributes_eval_dev_v1
```

2026-12-18 在 60 张已复核开发集写真上使用 CLIP `ViT-B/32` 实际运行，失败数为 0。以下为同一批数据的对照结果，数值均为百分比：

| 指标 | V1 原图基线 | 当前默认方案 |
| --- | ---: | ---: |
| 场景 Top-1 Accuracy | 55.00 | **66.67** |
| 场景 Macro-F1 | 72.28 | **81.50** |
| 场景 Top-3 命中率 | 91.67 | **98.33** |
| 服装类型 Top-1 Micro-F1 | 47.74 | **55.48** |
| 服装类型 Top-2 Micro-F1 | 69.77 | **74.42** |
| 服装类型 Top-2 完全匹配率 | 33.33 | **41.67** |
| 服装颜色 Top-1 Micro-F1 | 57.67 | **58.90** |
| 服装颜色 Top-2 Micro-F1 | 66.37 | **68.16** |
| 服装颜色 Top-2 Macro-F1 | 66.51 | **73.07** |
| 服装颜色 Top-2 完全匹配率 | 40.00 | **41.67** |

当前默认方案共享场景与服装计算，并对服装区域额外编码一次；最近一次 CPU 对照运行中，三任务平均耗时由 72.10 增至 122.20 ms／张（耗时会随运行环境波动）。服装类型 Top-2 Macro-F1 由 66.78 小幅降至 66.44，因此不宣称所有指标均有提升。普通中心裁剪、原图融合和动态 Top-k 未稳定优于基线，没有设为默认。

风格任务保留 V1：单提示词 Top-1／Macro-F1／Top-3 为 36.67／24.04／71.67，多提示词为 45.00／16.89／71.67。V2 与 V2.1 未稳定超过 V1，不作为默认。

**结论边界**：以上均为开发集结果，不是独立测试集成绩。场景只有室内场景、自然环境两类有真实样本；服装颜色只有黑、白、红、蓝四类有真实样本。服装 Top-1／Top-2 是未做阈值校准的零样本基线，停车场与蓝色制服仍是主要 Badcase。私人写真、真实标注和生成报告均由 `.gitignore` 排除，仓库只保留代码、聚合指标和复现方法。

## 四、质量保障与自动化测试

当前包含 **53 项 unittest**：23 项覆盖风格评测与报告，3 项覆盖标注模板，9 项覆盖人像多任务标注，5 项覆盖 SQLite 数据版本、预测和实验记录，5 项覆盖提示词版本，8 项覆盖人像属性评测。测试使用合成数据，不需要下载 CLIP 权重，也不依赖个人写真。

执行环境：VS Code PowerShell 终端。当前目录为项目根目录。

```powershell
conda run --no-capture-output -n lensmind python -m unittest discover -s tests -v
```

也可以在安装 `.[dev]` 后使用 pytest 运行同一套测试：

```powershell
conda run --no-capture-output -n lensmind python -m pytest
```

质量交付物：

- [测试计划与用例清单](docs/TEST_PLAN.md)：测试范围、40 项用例分布和验收标准。
- [Badcase 分类与闭环](docs/BADCASE_ANALYSIS.md)：数据、标注、模型和工程异常的分类及复验方式。
- [回归报告](docs/REGRESSION_REPORT.md)：实际测试环境、结果和未执行项。
- [GitHub Actions 自动测试](.github/workflows/tests.yml)：推送和 Pull Request 时在 Python 3.11 环境重新运行全部测试。

问题处理遵循“报告发现 → 分类与复现 → 修复 → 增加回归用例 → 全量复验”。推理失败会写入预测与 Badcase 文件，并计为未命中，不会为了让指标更好看而删除失败样本。

## 五、策展结果说明

- CLIP 输出黑白、复古、电影感、极简、清新明亮、暗调情绪、高饱和和纪实八类中的 Top-3。
- CLIP 分数是八类固定标签之间的相对匹配度；只有带人工真值的独立评测才能计算准确率。
- PCA 仅用于观察 CLIP 视觉特征的相似性，不代表真实类别边界。
- CSV 使用 UTF-8 BOM，可直接用 Excel 打开，且不导出长 embedding。
- FID 不适用于本项目的风格分类评测。

## 六、项目目录

- `app.py`：Streamlit 入口。
- `data/images/`：放置待分析照片，默认不上传。
- `data/annotations/`：本地人工标注表，CSV 默认不上传。
- `data/database/`：保存 SQLite 数据库，默认不上传。
- `docs/ANNOTATION_GUIDE.md`：标签定义、歧义处理和数据集纪律。
- `docs/TEST_PLAN.md`：测试范围、用例清单和验收标准。
- `docs/BADCASE_ANALYSIS.md`：问题分类、分析证据与闭环流程。
- `docs/REGRESSION_REPORT.md`：真实回归执行记录。
- `reports/`：真实实验输出及报告格式说明，生成结果默认不上传。
- `src/lensmind/evaluation.py`：标注校验、推理记录和分类指标计算。
- `src/lensmind/portrait_attribute_evaluation.py`：场景提示词、服装裁剪与多标签指标。
- `scripts/evaluate.py`：风格模型加载、提示词策略对比与报告生成。
- `scripts/evaluate_portrait_attributes.py`：场景和服装真实评测与报告生成。
- `tests/`：53 项自动化测试。
- `SHARING.md`：接收者使用分享包的详细说明。

请勿将照片、照片拼图、真实标注、数据库、模型权重或 Conda 环境提交到代码仓库。

## 七、生成 Windows 分享包

发送者在 VS Code PowerShell 终端、项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package_windows.ps1
```

输出为 `dist/LensMind-Windows.zip`。默认不包含用户照片、SQLite 数据库、Conda 环境、缓存或模型权重。

对外分享时，请同时提醒接收者首先阅读 [SHARING.md](SHARING.md)。
