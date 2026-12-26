CC = aarch64-linux-gnu-gcc
CFLAGS = -std=gnu11 -Wall -Wextra -O2
bin/a1: src/a1.c src/bsp.c src/quant.c src/plan.c tests/dual.c src/spatial.c tests/spatial.c src/tensor.c tests/tensor.c src/examples.c src/yolo.c src/qwen.c src/main.c src/a1.h src/bsp.h src/quant.h src/tensor.h src/program.h src/plan.h src/spatial.h src/encode.h src/models.h
	mkdir -p bin
	$(CC) $(CFLAGS) src/a1.c src/bsp.c src/quant.c src/plan.c tests/dual.c src/spatial.c tests/spatial.c src/tensor.c tests/tensor.c src/examples.c src/yolo.c src/qwen.c src/main.c -o $@ -lm -pthread
