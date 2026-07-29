# LensMind

LensMind 是一个 Python 课程大作业：使用传统图像特征和预训练视觉模型，对摄影作品进行风格识别与辅助策展。

当前版本已完成：

- JPEG、PNG 和 WebP 图片扫描。
- 图片尺寸、格式、EXIF 拍摄时间提取。
- 亮度、饱和度、对比度和暖冷色倾向分析。
- SQLite 持久化和基于 SHA-256 的增量缓存。
- OpenAI 官方 CLIP `ViT-B/32` 八类摄影风格识别。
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

## 三、运行测试

执行环境：VS Code PowerShell 终端。  
当前目录：项目根目录。

```powershell
conda run --no-capture-output -n lensmind python -m pytest
```

预期结果：所有测试通过，命令退出码为 0。

## 四、策展结果说明

- CLIP 输出黑白、复古、电影感、极简、清新明亮、暗调情绪、高饱和和纪实八类中的 Top-3。
- CLIP 分数是八类固定标签之间的相对匹配度，不是经人工真值标注验证的准确率。
- PCA 仅用于观察 CLIP 视觉特征的相似性，不代表真实类别边界。
- CSV 使用 UTF-8 BOM，可直接用 Excel 打开，且不导出长 embedding。

## 五、项目目录

- `app.py`：Streamlit 入口。
- `data/images/`：放置待分析照片。
- `data/database/`：保存 SQLite 数据库。
- `src/lensmind/`：项目核心代码。
- `tests/`：自动化测试。
- `scripts/`：环境检查、Windows 安装和分发脚本。
- `SHARING.md`：接收者使用分享包的详细说明。

请勿将照片、数据库、模型权重或 Conda 环境提交到代码仓库。

## 六、生成 Windows 分享包

发送者在 VS Code PowerShell 终端、项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package_windows.ps1
```

输出为 `dist/LensMind-Windows.zip`。默认不包含用户照片、SQLite 数据库、Conda 环境、缓存或模型权重。

对外分享时，请同时提醒接收者首先阅读 [SHARING.md](SHARING.md)。
