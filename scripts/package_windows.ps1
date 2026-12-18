[CmdletBinding()]
param(
    [string]$OutputPath = "dist/LensMind-Windows.zip",
    [switch]$IncludeTests,
    [switch]$IncludeImages
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Destination = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $OutputPath))

if (-not $Destination.StartsWith($ProjectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "输出路径必须位于项目目录内：$Destination"
}

$DestinationDirectory = Split-Path -Parent $Destination
New-Item -ItemType Directory -Force -Path $DestinationDirectory | Out-Null
if (Test-Path -LiteralPath $Destination) {
    Remove-Item -LiteralPath $Destination -Force
}

$RootFiles = @(
    "app.py",
    ".gitignore",
    "environment.yml",
    "pyproject.toml",
    "README.md",
    "SHARING.md",
    "setup_lensmind.bat",
    "start_lensmind.bat"
)
$SourceDirectories = @(".streamlit", "src", "scripts", "docs")
if ($IncludeTests) { $SourceDirectories += "tests" }

$Files = New-Object System.Collections.Generic.List[System.IO.FileInfo]
foreach ($RelativeFile in $RootFiles) {
    $Path = Join-Path $ProjectRoot $RelativeFile
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "缺少打包所需文件：$RelativeFile"
    }
    $Files.Add((Get-Item -LiteralPath $Path))
}
foreach ($RelativeDirectory in $SourceDirectories) {
    $Directory = Join-Path $ProjectRoot $RelativeDirectory
    Get-ChildItem -LiteralPath $Directory -Recurse -File | Where-Object {
        $_.FullName -notmatch "__pycache__|\.pyc$|\.egg-info"
    } | ForEach-Object { $Files.Add($_) }
}

# 仅保留空目录和报告结构说明；真实照片、标注 CSV、照片拼图和数据库不进入分享包。
foreach ($Placeholder in @(
    "data/images/.gitkeep",
    "data/database/.gitkeep",
    "data/annotations/.gitkeep",
    "data/portrait_images/.gitkeep",
    "reports/README.md"
)) {
    $Path = Join-Path $ProjectRoot $Placeholder
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        $Files.Add((Get-Item -LiteralPath $Path))
    }
}
if ($IncludeImages) {
    Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "data/images") -Recurse -File | Where-Object {
        $_.Name -ne ".gitkeep"
    } | ForEach-Object { $Files.Add($_) }
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Archive = [System.IO.Compression.ZipFile]::Open(
    $Destination,
    [System.IO.Compression.ZipArchiveMode]::Create
)
try {
    foreach ($File in ($Files | Sort-Object FullName -Unique)) {
        $RelativePath = $File.FullName.Substring($ProjectRoot.Length).TrimStart("\", "/")
        $EntryName = "LensMind/" + $RelativePath.Replace("\", "/")
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $Archive,
            $File.FullName,
            $EntryName,
            [System.IO.Compression.CompressionLevel]::Optimal
        ) | Out-Null
    }
} finally {
    $Archive.Dispose()
}

$Result = Get-Item -LiteralPath $Destination
Write-Host "[完成] 分享包已生成：$($Result.FullName)" -ForegroundColor Green
Write-Host "[信息] 文件大小：$([Math]::Round($Result.Length / 1MB, 2)) MB"
if (-not $IncludeImages) {
    Write-Host "[隐私] 未包含 data/images 中的照片。"
}
Write-Host "[隐私] 未包含数据库、Conda 环境、缓存和模型权重。"
