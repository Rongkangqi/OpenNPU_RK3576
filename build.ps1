# Pass a Zig 0.13.0 executable path, or put zig on PATH.
param([string]$Zig = "zig")
$ErrorActionPreference = "Stop"
$compiler = (Get-Command $Zig -CommandType Application).Source
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Path bin -Force | Out-Null
    & $compiler cc -target aarch64-linux-gnu.2.28 -std=gnu11 -Wall -Wextra -O2 -s src/a1.c src/bsp.c src/quant.c src/plan.c tests/dual.c src/spatial.c tests/spatial.c src/tensor.c tests/tensor.c src/main.c src/examples.c src/yolo.c src/qwen.c -lm -pthread -o bin/a1
    if ($LASTEXITCODE -ne 0) { throw "Cross compilation failed" }
    Get-FileHash bin/a1 -Algorithm SHA256
} finally { Pop-Location }
