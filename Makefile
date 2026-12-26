CC = aarch64-linux-gnu-gcc
CFLAGS = -std=gnu11 -Wall -Wextra -O2
LIBSRC = src/a1.c src/bsp.c src/quant.c src/plan.c src/spatial.c src/tensor.c src/graph.c
CLI = tests/dual.c tests/spatial.c tests/tensor.c src/examples.c src/yolo.c src/qwen.c src/main.c
HEADERS = $(wildcard src/*.h)

.PHONY: all
all: bin/a1 bin/liba1.so bin/compute bin/inspect

bin:
	mkdir -p bin

bin/a1: $(LIBSRC) $(CLI) $(HEADERS) | bin
	$(CC) $(CFLAGS) -Isrc $(LIBSRC) $(CLI) -o $@ -lm -pthread

bin/liba1.so: $(LIBSRC) $(HEADERS) src/exports.map | bin
	$(CC) $(CFLAGS) -Isrc $(LIBSRC) -shared -fPIC -Wl,--version-script=src/exports.map -Wl,-soname,liba1.so -o $@ -lm -pthread

bin/%: examples/%.c bin/liba1.so $(HEADERS) | bin
	$(CC) $(CFLAGS) -Isrc $< -Lbin -la1 -lm -o $@
