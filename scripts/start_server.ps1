<#
.SYNOPSIS
  啟動 llama-server（本地模型服務），給排課助理呼叫。

.DESCRIPTION
  預設的資料夾配置（都以專案的上一層為準）：
    E:\生成式AI期末\course-planner   專案
    E:\生成式AI期末\llama.cpp        llama-server.exe 與 CUDA DLL
    E:\生成式AI期末\models           模型下載位置

  預設用 -hf 從 Hugging Face 下載 Qwen3.6-35B-A3B Q4_K_M（約 21 GB，第一次啟動會自動下載，
  視覺投影檔 mmproj 也會一起下載）。
  啟動完成後畫面會出現 "server is listening"，這個視窗要一直開著。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start_server.ps1

.EXAMPLE
  # 只印出會執行的指令，不真的啟動
  powershell -ExecutionPolicy Bypass -File scripts\start_server.ps1 -DryRun

.EXAMPLE
  # 讓前 30 層的 MoE 專家放 CPU、其餘放 GPU（數字越小放越多到 GPU，越快但越吃 VRAM）
  powershell -ExecutionPolicy Bypass -File scripts\start_server.ps1 -CpuMoe 30
#>
param(
    [string]$LlamaDir = "",                                   # llama-server.exe 所在資料夾；空白 = 專案旁邊的 llama.cpp
    [string]$Hf = "ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M",     # Hugging Face 模型（沒給 -Model 時使用）
    [string]$Model = "",                                      # 本機 .gguf 路徑，有給就優先使用
    [string]$MmProj = "",                                     # 本機視覺投影檔（搭配 -Model）
    [string]$CacheDir = "",                                   # -hf 下載位置；空白 = 專案旁邊的 models
    [int]$CpuMoe = 99,                                        # 前幾層的 MoE 專家放 CPU；99 = 全部
    [int]$Ctx = 32768,                                        # context 長度
    [ValidateSet("auto", "on", "off")][string]$Reasoning = "auto",  # auto：由每次請求的 enable_thinking 決定
    [int]$ReasoningBudget = 4096,                             # thinking 最多幾個 token；-1 不限制
    [int]$MoeCacheMib = 0,                                    # >0 時啟用 MoE 專家的 GPU 快取（新版 llama.cpp 才有）
    [int]$UBatch = 2048,                                      # >0 時設定 -b/-ub；12/1 實測 2048 讀入快 2.3 倍（0 = llama.cpp 預設 512）
    [int]$Port = 8080,                                        # 要和 config.yaml 的 llm.base_url 一致
    [switch]$NoVision,                                        # 不載入視覺投影檔，省一點 VRAM
    [switch]$DryRun                                           # 只印出指令，不啟動
)

$ErrorActionPreference = "Stop"
$workspace = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent   # 專案的上一層
if (-not $LlamaDir) { $LlamaDir = Join-Path $workspace "llama.cpp" }
if (-not $CacheDir) { $CacheDir = Join-Path $workspace "models" }

$exe = Join-Path $LlamaDir "llama-server.exe"
if (-not (Test-Path $exe)) {
    Write-Host "找不到 $exe" -ForegroundColor Red
    Write-Host "請到 https://github.com/ggml-org/llama.cpp/releases 下載 Windows CUDA 版，"
    Write-Host "把 llama-…-bin-win-cuda-13.x-x64.zip 和 cudart-llama-bin-win-cuda-13.x-x64.zip 都解壓到 $LlamaDir"
    Write-Host "或用 -LlamaDir 指定 llama-server.exe 所在的資料夾。"
    exit 1
}

$argList = @()
if ($Model) {
    $argList += @("-m", $Model)
    if ($MmProj) { $argList += @("--mmproj", $MmProj) }
} else {
    $argList += @("-hf", $Hf)
    if ($NoVision) { $argList += "--no-mmproj" }
}
$argList += @(
    "-c", $Ctx,
    "-ngl", 99,
    "--n-cpu-moe", $CpuMoe,
    "-fa", "on",
    "--jinja",
    "--reasoning", $Reasoning,
    "--reasoning-budget", $ReasoningBudget,
    "--host", "127.0.0.1",
    "--port", $Port
)
if ($MoeCacheMib -gt 0) { $argList += @("--moe-cache-mib", $MoeCacheMib) }
if ($UBatch -gt 0) { $argList += @("-b", $UBatch, "-ub", $UBatch) }

Write-Host "模型下載位置：$CacheDir"
Write-Host "執行：$exe $($argList -join ' ')" -ForegroundColor Cyan
if ($DryRun) { exit 0 }

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
$env:LLAMA_CACHE = $CacheDir
Write-Host "看到 'server is listening' 後，另開視窗執行 scripts\bench_llm.py。按 Ctrl+C 停止。" -ForegroundColor Yellow
& $exe @argList
