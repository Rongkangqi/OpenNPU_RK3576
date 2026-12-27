CC = aarch64-linux-gnu-gcc
CFLAGS = -std=gnu11 -Wall -Wextra -O2
LIBSRC = src/normalize.c src/queue.c src/a1.c src/bsp.c src/quant.c src/plan.c src/spatial.c src/tensor.c src/graph.c
CLI = tests/dual.c tests/spatial.c tests/tensor.c src/examples.c src/yolo.c src/qwen.c src/main.c
HEADERS = $(wildcard src/*.h) kernel/opennpu_uapi.h
OPEN = src/dma.c $(subst src/bsp.c,src/open.c,$(LIBSRC))

.PHONY: all open
all: bin/a1 bin/liba1.so bin/compute bin/inspect open
open: bin/a1-open bin/liba1-open.so bin/compute-open bin/open-abi bin/open-pair bin/open-dma bin/open-import bin/open-quant bin/a1-graph bin/a1-onnx bin/a1-cpp bin/a1-sdk-test

bin:
	mkdir -p bin

bin/a1: $(LIBSRC) $(CLI) $(HEADERS) | bin
	$(CC) $(CFLAGS) -Isrc $(LIBSRC) $(CLI) -o $@ -lm -pthread

bin/liba1.so: $(LIBSRC) $(HEADERS) src/exports.map | bin
	$(CC) $(CFLAGS) -Isrc $(LIBSRC) -shared -fPIC -Wl,--version-script=src/exports.map -Wl,-soname,liba1.so -o $@ -lm -pthread

bin/%: examples/%.c bin/liba1.so $(HEADERS) | bin
	$(CC) $(CFLAGS) -Isrc $< -Lbin -la1 -lm -o $@

bin/a1-open: $(OPEN) $(CLI) src/camera.c $(HEADERS) | bin
	$(CC) $(CFLAGS) -DA1_OPEN -Isrc $(OPEN) $(CLI) src/camera.c -o $@ -ldl -lm -pthread

bin/liba1-open.so: $(OPEN) $(HEADERS) src/exports.map | bin
	$(CC) $(CFLAGS) -DA1_OPEN -Isrc $(OPEN) -shared -fPIC -Wl,--version-script=src/exports.map -Wl,-soname,liba1-open.so -o $@ -lm -pthread

bin/compute-open: examples/compute.c bin/liba1-open.so $(HEADERS) | bin
	$(CC) $(CFLAGS) -Isrc $< -Lbin -la1-open -lm -o $@

bin/open-abi: tests/open-abi.c kernel/opennpu_uapi.h | bin
	$(CC) $(CFLAGS) $< -o $@

bin/open-pair: tests/open-pair.c kernel/opennpu_uapi.h | bin
	$(CC) $(CFLAGS) $< -o $@

bin/open-dma: tests/open-dma.c kernel/opennpu_uapi.h | bin
	$(CC) $(CFLAGS) $< -o $@
bin/open-quant: tests/open-quant.c src/dma.c src/open.c $(HEADERS) | bin
	$(CC) $(CFLAGS) -DA1_OPEN -Isrc tests/open-quant.c src/dma.c src/open.c -o $@

bin/open-import: tests/open-import.c src/dma.c src/open.c $(HEADERS) | bin
	$(CC) $(CFLAGS) -DA1_OPEN -Isrc tests/open-import.c src/dma.c src/open.c -o $@

CXX = aarch64-linux-gnu-g++
bin/a1-cpp: examples/client.cpp src/inference.hpp src/inference.h bin/liba1-open.so | bin
	$(CXX) -std=c++17 -Wall -Wextra -O2 -Isrc $< -Lbin -la1-open -o $@ -lm -pthread

bin/a1-sdk-test: tests/sdk.c bin/liba1-open.so $(HEADERS) | bin
	$(CC) $(CFLAGS) -Isrc $< -Lbin -la1-open -o $@ -lm -pthread

bin/a1-onnx: $(OPEN) src/onnx.c $(HEADERS) | bin
	$(CC) $(CFLAGS) -DA1_OPEN -Isrc $(OPEN) src/onnx.c -o $@ -lm -pthread

bin/a1-graph: $(OPEN) src/runner.c $(HEADERS) | bin
	$(CC) $(CFLAGS) -DA1_OPEN -Isrc $(OPEN) src/runner.c -o $@ -lm -pthread
