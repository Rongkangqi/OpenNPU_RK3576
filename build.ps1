# Pass a Zig 0.13.0 executable path, or put zig on PATH.
param([string]$Zig = "zig")
$ErrorActionPreference = "Stop"
$compiler = (Get-Command $Zig -CommandType Application).Source
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Path bin -Force | Out-Null
    $flags = @("cc","-target","aarch64-linux-gnu.2.28","-std=gnu11","-Wall","-Wextra","-O2","-s","-Isrc")
    $lib = @("src/normalize.c","src/queue.c","src/a1.c","src/bsp.c","src/quant.c","src/plan.c","src/spatial.c","src/tensor.c","src/graph.c")
    & $compiler @flags @lib tests/dual.c tests/spatial.c tests/tensor.c src/main.c src/examples.c src/yolo.c src/qwen.c -lm -pthread -o bin/a1
    if ($LASTEXITCODE -ne 0) { throw "CLI compilation failed" }
    & $compiler @flags @lib -shared -fPIC "-Wl,--version-script=src/exports.map" "-Wl,-soname,liba1.so" -lm -pthread -o bin/liba1.so
    if ($LASTEXITCODE -ne 0) { throw "Library compilation failed" }
    foreach ($program in @("compute","inspect")) {
        & $compiler @flags "examples/$program.c" -Lbin -la1 -lm -o "bin/$program"
        if ($LASTEXITCODE -ne 0) { throw "Client compilation failed" }
    }
    $independent = $lib -replace "src/bsp.c","src/open.c"
    $independent += "src/dma.c"
    & $compiler @flags -DA1_OPEN @independent tests/dual.c tests/spatial.c tests/tensor.c src/main.c src/examples.c src/yolo.c src/qwen.c src/camera.c -ldl -lm -pthread -o bin/a1-open
    if ($LASTEXITCODE -ne 0) { throw "OpenNPU CLI build failed" }
    & $compiler @flags -DA1_OPEN @independent -shared -fPIC "-Wl,--version-script=src/exports.map" "-Wl,-soname,liba1-open.so" -lm -pthread -o bin/liba1-open.so
    if ($LASTEXITCODE -ne 0) { throw "OpenNPU library build failed" }
    & $compiler @flags examples/compute.c -Lbin -la1-open -lm -o bin/compute-open
    if ($LASTEXITCODE -ne 0) { throw "OpenNPU client build failed" }
    & $compiler @flags tests/open-abi.c -o bin/open-abi
    if ($LASTEXITCODE -ne 0) { throw "OpenNPU ABI tests build failed" }
    & $compiler @flags tests/open-pair.c -o bin/open-pair
    if ($LASTEXITCODE -ne 0) { throw "OpenNPU pair tests build failed" }
    & $compiler @flags tests/open-dma.c -o bin/open-dma
    if ($LASTEXITCODE -ne 0) { throw "OpenNPU DMA tests build failed" }
    & $compiler @flags tests/open-quant.c src/dma.c src/open.c -DA1_OPEN -o bin/open-quant
    if ($LASTEXITCODE -ne 0) { throw "Dual quantization tests failed to build" }
    & $compiler @flags tests/open-import.c src/dma.c src/open.c -DA1_OPEN -o bin/open-import
    if ($LASTEXITCODE -ne 0) { throw "DMA-BUF test compilation failed" }
    & $compiler @flags -DA1_OPEN @independent src/runner.c -lm -pthread -o bin/a1-graph
    if ($LASTEXITCODE -ne 0) { throw "Graph runner compilation failed" }
    & $compiler @flags -DA1_OPEN @independent src/onnx.c -lm -pthread -o bin/a1-onnx
    if ($LASTEXITCODE -ne 0) { throw "Standalone ONNX build failed" }
    & $compiler @flags tests/sdk.c -Lbin -la1-open -lm -pthread -o bin/a1-sdk-test
    if ($LASTEXITCODE -ne 0) { throw "SDK test compilation failed" }
    $cppFlags = $flags -replace "-std=gnu11","-std=c++17"
    & $compiler @cppFlags -fno-exceptions -fno-rtti examples/client.cpp -Lbin -la1-open -lm -pthread -o bin/a1-cpp
    if ($LASTEXITCODE -ne 0) { throw "C++ test compilation failed" }
    Get-FileHash bin/a1-sdk-test,bin/a1-cpp,bin/a1-onnx,bin/open-quant,bin/a1-graph,bin/open-import,bin/a1,bin/liba1.so,bin/compute,bin/inspect,bin/a1-open,bin/liba1-open.so,bin/compute-open,bin/open-abi,bin/open-pair,bin/open-dma -Algorithm SHA256
} finally { Pop-Location }
