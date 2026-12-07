# Low-memory NVFP4 preset for an SM120 GPU sharing VRAM with a game.
# Context, action history and reasoning history use the server defaults.
[CmdletBinding()]
param(
    [string]$ModelPath,
    [string]$ServerHost,
    [ValidateRange(1, 65535)][int]$Port,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$ServerArgs = @()
)
$ErrorActionPreference = 'Stop'
$defaults = @{
    NVFP4_MODE = 'native'; NVFP4_VRAM_BUDGET_GIB = '0'
    PINNED_EMBED_OFFLOAD = '1'; KV_CACHE_DTYPE = 'fp8'
    PREFILL_CHUNK = '512'
    FUSED_FP8_DECODE = '1'
}
$added = @()
try {
    foreach ($name in $defaults.Keys) {
        if ([Environment]::GetEnvironmentVariable($name)) { continue }
        [Environment]::SetEnvironmentVariable($name, $defaults[$name])
        $added += $name
    }
    & (Join-Path $PSScriptRoot 'start.ps1') @PSBoundParameters
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} finally {
    foreach ($name in $added) { [Environment]::SetEnvironmentVariable($name, $null) }
}
