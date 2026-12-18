[CmdletBinding()]
# 保留 UTF-8 BOM，确保 Windows PowerShell 5.1 正确读取中文输出。
param(
    [switch]$SkipModel,
    [switch]$CreateSamples
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $ProjectRoot

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Invoke-External {
    param(
        [string]$Description,
        [scriptblock]$Action
    )
    Write-Step $Description
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "$Description 失败，退出码：$LASTEXITCODE"
    }
}

function Install-TorchCpu {
    Write-Step "安装 CPU 版 PyTorch 2.10.0 与 torchvision 0.25.0"
    & conda run --no-capture-output -n lensmind python -m pip install `
        --timeout 120 --retries 2 `
        torch==2.10.0 torchvision==0.25.0 `
        --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -eq 0) {
        return
    }

    Write-Host "普通 pip 下载失败，改用 PyTorch 官方 wheel 直链和断点续传。" -ForegroundColor Yellow
    $Curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if (-not $Curl) {
        throw "未找到 curl.exe，无法执行 PyTorch 断点下载。"
    }

    $WheelDirectory = Join-Path ([System.IO.Path]::GetTempPath()) "lensmind-wheels"
    New-Item -ItemType Directory -Force -Path $WheelDirectory | Out-Null
    $TorchWheel = Join-Path $WheelDirectory "torch-2.10.0+cpu-cp311-cp311-win_amd64.whl"
    $VisionWheel = Join-Path $WheelDirectory "torchvision-0.25.0+cpu-cp311-cp311-win_amd64.whl"
    $TorchUrl = "https://download-r2.pytorch.org/whl/cpu/torch-2.10.0%2Bcpu-cp311-cp311-win_amd64.whl"
    $VisionUrl = "https://download-r2.pytorch.org/whl/cpu/torchvision-0.25.0%2Bcpu-cp311-cp311-win_amd64.whl"

    & curl.exe -L --retry 3 --retry-delay 5 --continue-at - --output $TorchWheel $TorchUrl
    if ($LASTEXITCODE -ne 0) { throw "torch wheel 下载失败。" }
    & curl.exe -L --retry 3 --retry-delay 5 --continue-at - --output $VisionWheel $VisionUrl
    if ($LASTEXITCODE -ne 0) { throw "torchvision wheel 下载失败。" }

    & conda run --no-capture-output -n lensmind python -m pip install $TorchWheel $VisionWheel
    if ($LASTEXITCODE -ne 0) { throw "本地 PyTorch wheel 安装失败。" }
}

try {
    Write-Host "LensMind Windows 一键安装" -ForegroundColor Green
    Write-Host "项目目录：$ProjectRoot"

    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw "未找到 conda。请先安装 Miniconda/Anaconda，并重新打开终端。"
    }

    & conda run -n lensmind python --version *> $null
    if ($LASTEXITCODE -ne 0) {
        Invoke-External "创建独立 lensmind Python 3.11 环境" {
            conda env create -f environment.yml
        }
    } else {
        Write-Host "[正常] 已找到 lensmind 环境，将复用并更新该环境。" -ForegroundColor Green
    }

    Invoke-External "安装 LensMind 基础依赖与测试工具" {
        conda run --no-capture-output -n lensmind python -m pip install -e ".[dev]"
    }

    if (-not $SkipModel) {
        Install-TorchCpu
        Invoke-External "安装 CLIP 轻量依赖" {
            conda run --no-capture-output -n lensmind python -m pip install ftfy regex tqdm
        }
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            throw "未找到 Git。请安装 Git for Windows 后重新运行安装脚本。"
        }
        Invoke-External "从 OpenAI 官方仓库安装 CLIP" {
            conda run --no-capture-output -n lensmind python -m pip install --no-deps git+https://github.com/openai/CLIP.git
        }
    }

    if ($CreateSamples) {
        Invoke-External "生成四张可删除的演示图片" {
            conda run --no-capture-output -n lensmind python scripts/create_demo_images.py
        }
    }

    $CheckArguments = @("run", "--no-capture-output", "-n", "lensmind", "python", "scripts/check_environment.py")
    if (-not $SkipModel) {
        $CheckArguments += "--load-model"
    }
    Invoke-External "执行最终环境检查" {
        & conda @CheckArguments
    }

    Write-Host "`n[完成] LensMind 安装成功。现在可双击 start_lensmind.bat 启动。" -ForegroundColor Green
    exit 0
} catch {
    Write-Host "`n[失败] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "请保留本窗口中的完整错误信息，便于定位问题。" -ForegroundColor Yellow
    exit 1
}
