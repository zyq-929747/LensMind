# LensMind Windows 分享包使用说明（VS Code 方式）

这份说明面向收到 `LensMind-Windows.zip` 的使用者。推荐使用 VS Code 集成终端安装和启动，因为它能保留完整输出，遇到问题时不会像双击 `.bat` 那样出现窗口闪退后无法看到报错。

## 1. 接收者需要准备

- Windows 10 或 Windows 11（64 位）。
- Visual Studio Code。
- VS Code 的 Microsoft Python 扩展。
- Miniconda 或 Anaconda。
- Git for Windows。
- 稳定网络：首次安装依赖并下载约 354 MB 的 CLIP 权重。
- 建议至少 8 GB 内存和 3 GB 可用磁盘空间。

## 2. 完整解压项目

1. 右键 `LensMind-Windows.zip`，选择“全部解压”。
2. 建议解压到简单路径，例如 `D:\LensMind`。
3. 不要在 ZIP 压缩包内部直接打开 `app.py` 或运行脚本。
4. 解压后的项目根目录应包含 `app.py`、`environment.yml`、`src`、`scripts` 和 `data` 等内容。

## 3. 用 VS Code 打开正确文件夹

1. 打开 VS Code。
2. 选择“文件 → 打开文件夹”。
3. 选择解压后、能直接看到 `app.py` 的 LensMind 目录。
4. 选择“终端 → 新建终端”。
5. 终端右上角显示 PowerShell 即可。

在终端执行：

```powershell
Get-Location
Get-ChildItem
```

如果输出中没有 `app.py`，说明当前目录不正确。应重新使用“打开文件夹”选择项目根目录。

## 4. 确认 Conda 可用

执行：

```powershell
conda --version
```

如果能显示 Conda 版本，继续下一步。

如果提示“无法将 conda 识别为命令”，先打开 Anaconda Prompt，然后执行：

```cmd
cd /d D:\LensMind
code .
```

将 `D:\LensMind` 替换为自己的解压目录。这样会从已配置 Conda 的 Anaconda Prompt 启动 VS Code。

如果 `code` 命令也不可用，在 Anaconda Prompt 执行：

```cmd
conda init powershell
```

执行完后，完全关闭 VS Code，再重新打开项目文件夹。

## 5. 首次安装 LensMind

执行环境：VS Code PowerShell 终端。  
当前目录：能看到 `app.py` 的项目根目录。

执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

安装脚本会创建名为 `lensmind` 的独立 Conda 环境，不会修改其他项目的 Python 环境。

首次安装可能较慢，尤其是 PyTorch 和 CLIP 权重下载阶段。只要终端没有重新出现 PowerShell 命令提示符，就表示安装程序仍在运行，不要关闭终端。

正常结束时会显示：

```text
[完成] LensMind 安装成功。
```

如果安装失败，保留从第一条红色错误到终端底部的完整输出。

## 6. 检查环境

安装后执行：

```powershell
conda run --no-capture-output -n lensmind python scripts\check_environment.py
```

预期最后显示：

```text
[完成] LensMind 环境检查全部通过。
```

如果检查未通过，不要继续启动网站，应先根据终端中显示的具体模块名称和原因处理。

## 7. 在 VS Code 中选择解释器

1. 按 `Ctrl+Shift+P`。
2. 搜索 `Python: Select Interpreter`。
3. 选择路径中包含 `envs\lensmind\python.exe` 的解释器。

不要选择其他课程的环境，也不要将 LensMind 的依赖安装到其他项目环境中。

## 8. 启动网站

在 VS Code PowerShell 终端执行：

```powershell
conda run --no-capture-output -n lensmind python -m streamlit run app.py --server.headless=false --browser.gatherUsageStats=false
```

正常启动后，终端不会返回 PowerShell 命令提示符，而是持续显示 Streamlit 运行信息，其中包含：

```text
Local URL: http://localhost:8501
```

如果浏览器没有自动打开，手动访问 <http://localhost:8501>。

### 重要：不要关闭启动终端

Streamlit 网站依赖终端中正在运行的 Python 进程。

- 只关闭浏览器：网站服务仍在运行。
- 关闭终端或 VS Code：网站服务停止，`localhost:8501` 无法访问。
- 正常停止项目：在运行 Streamlit 的终端按 `Ctrl+C`。

## 9. 放入照片并执行分析

1. 将照片复制到 `data/images/`。
2. 当前支持 JPEG、JPG、PNG 和 WebP。
3. 当前不支持 Sony ARW 等 RAW 格式。
4. 在网页中点击“扫描并分析图片”。
5. 基础特征完成后，点击“运行 CLIP 风格识别”。
6. 在“策展概览”和“图片画廊”查看结果。
7. 在“数据与导出”中下载 CSV。

用户数据保存在本机 `data/database/lensmind.db`。

## 10. 常见问题

### 问题 1：输入命令后终端一直没有输出

确认命令包含：

```text
--no-capture-output
```

请使用本说明中的完整命令，不要改成简写的 `conda run -n lensmind ...`。

### 问题 2：浏览器无法打开 localhost:8501

先检查 VS Code 终端：

- 如果终端已经重新出现 `PS ...>` 提示符，说明 Streamlit 已经退出，网站服务并没有运行。
- 如果终端有红色 traceback，保留完整报错。
- 只有终端持续运行并显示 `Local URL` 时，才访问对应地址。

### 问题 3：8501 端口被占用

改用 8502 端口：

```powershell
conda run --no-capture-output -n lensmind python -m streamlit run app.py --server.port 8502 --server.headless=false --browser.gatherUsageStats=false
```

然后访问 <http://localhost:8502>。

### 问题 4：提示找不到 Git

安装 Git for Windows，完全关闭并重新打开 VS Code，再次执行安装命令。

### 问题 5：PyTorch 下载失败

安装脚本会尝试使用 PyTorch 官方 CPU 源；普通 pip 下载失败后，会尝试官方 wheel 直链和断点续传。如果两种方式都失败，检查网络、代理和磁盘空间，然后重新执行安装命令。

### 问题 6：想使用 `.bat` 快捷方式

项目仍保留 `setup_lensmind.bat` 和 `start_lensmind.bat`，但它们仅作为可选快捷入口。如果出现闪退、网站未打开或无法看到错误，应改用本文档中的 VS Code 终端方式。

## 11. 隐私与数据说明

默认分享包不包含发送者的：

- `data/images/` 和 `data/portrait_images/` 中的照片。
- `data/annotations/` 中的真实标注 CSV 和照片拼图。
- SQLite 数据库。
- Conda 环境。
- CLIP 模型权重和缓存。
- 自动化测试产物。

接收者的照片、标注和分析结果只保存在其本机项目目录中。

## 12. 发送者重新生成分享包

发送者在 VS Code PowerShell 终端、项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\package_windows.ps1
```

输出文件位于 `dist/LensMind-Windows.zip`。默认不包含照片和数据库。

只有在明确确认照片可以发送时，才使用 `-IncludeImages` 参数。
