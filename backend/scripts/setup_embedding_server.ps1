<#
.SYNOPSIS
使用 uv 离线准备或启动独立的 embedding 服务。
.DESCRIPTION
新环境从 embedding 项目锁和缓存安装；用 -UseExisting 时只检查并运行已有环境。
模型从本地路径或 Hugging Face 缓存加载，脚本不写入用户级环境变量。
.PARAMETER Gpu
新环境改用 CUDA 12.1 版 PyTorch；启动时使用 cuda:0，默认使用 CPU。
.PARAMETER EnvDir
独立环境路径，默认 D:\bge-m3-env。相对路径按启动脚本时的工作目录解析。
.PARAMETER HfHome
已准备的 Hugging Face 缓存路径，默认 D:\hf-cache。
.PARAMETER UseExisting
仅使用指定的已有虚拟环境，不同步依赖。
.PARAMETER Model
模型的本地目录或已缓存的模型名。省略时仅准备并检查环境。
.PARAMETER Port
embedding 服务监听端口，默认 8001。
#>
#requires -Version 5.1

[CmdletBinding()]
param(
    [switch]$Gpu,
    [string]$EnvDir = 'D:\bge-m3-env',
    [string]$HfHome = 'D:\hf-cache',
    [switch]$UseExisting,
    [string]$Model,
    [ValidateRange(1, 65535)][int]$Port = 8001
)

$ErrorActionPreference = 'Stop'
$uv = (Get-Command uv.exe -CommandType Application).Source
$backend = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$embeddingProject = Join-Path $PSScriptRoot 'embedding'
$environment = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($EnvDir)
$python = Join-Path $environment 'Scripts\python.exe'
if ($UseExisting) {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "找不到现有环境的解释器：$python" }
} elseif (Test-Path -LiteralPath $environment) {
    throw "环境目录已存在：$environment。使用 -UseExisting 检查，或另选新目录。"
}

if ($Model -and (Test-Path -LiteralPath $Model -PathType Container)) {
    $Model = (Resolve-Path -LiteralPath $Model).Path
}
$cache = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($HfHome)
$previousEnvironment = $env:UV_PROJECT_ENVIRONMENT
$previousHfHome = $env:HF_HOME
$previousHfOffline = $env:HF_HUB_OFFLINE
$previousTransformersOffline = $env:TRANSFORMERS_OFFLINE
try {
    $env:UV_PROJECT_ENVIRONMENT = $environment
    $env:HF_HOME = $cache
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'

    if (-not $UseExisting) {
        $syncArgs = @('sync', '--project', $embeddingProject, '--locked', '--offline', '--no-python-downloads')
        if ($Gpu) { $syncArgs += @('--no-default-groups', '--group', 'cu121') }
        & $uv @syncArgs
        if ($LASTEXITCODE -ne 0) { throw 'embedding 环境同步失败；请检查项目锁和本机 uv 缓存。' }
    }

    $runArgs = @('--directory', $backend, 'run', '--no-project', '--offline', '--no-python-downloads', '--python', $python, 'python')
    & $uv @runArgs -c 'from importlib.metadata import version; import fastapi, FlagEmbedding, torch, transformers, uvicorn; print({m.__name__: version(m.__name__) for m in (fastapi, FlagEmbedding, torch, transformers, uvicorn)})'
    if ($LASTEXITCODE -ne 0) { throw 'embedding 依赖检查失败。' }
    if ($Gpu) {
        & $uv @runArgs -c 'import torch; assert torch.cuda.is_available()'
        if ($LASTEXITCODE -ne 0) { throw '当前环境无法使用 CUDA。' }
    }
    if ($Model) {
        $device = if ($Gpu) { 'cuda:0' } else { 'cpu' }
        & $uv @runArgs -m scripts.embedding_server --model $Model --port $Port --device $device
        if ($LASTEXITCODE -ne 0) { throw 'embedding 服务启动失败。' }
    }
} finally {
    $env:UV_PROJECT_ENVIRONMENT = $previousEnvironment
    $env:HF_HOME = $previousHfHome
    $env:HF_HUB_OFFLINE = $previousHfOffline
    $env:TRANSFORMERS_OFFLINE = $previousTransformersOffline
}
