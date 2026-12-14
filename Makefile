# SPDX-License-Identifier: MIT
CROSS ?= aarch64-linux-gnu-
CC = $(CROSS)gcc
FLAGS = -O3 -mcpu=cortex-a76 -ffreestanding -fno-strict-aliasing -fno-stack-protector \
        -fno-pie -no-pie -ffast-math -nostdlib -static -Wall -Wextra -I. -Ibuild \
        -Wl,--build-id=none -T kernel.ld
SOURCES = boot.S platform.c uart.c inference.c chat.c pixels.c
CAMERA = drivers/camera
STORAGE = sd.c fat.c
PI = $(SOURCES) $(STORAGE) $(CAMERA)/camera.c $(CAMERA)/focus.c
HEADERS = sd.h vlm.h pixels.h unicode.h kernel.ld build/model.h
MODELS = models/LFM3-VL-2B-QAD-Q4_0.gguf models/mmproj-LFM3-VL-2B-Q8_0.gguf
QEMU = qemu-system-aarch64 -M virt -cpu max -m 3072 -smp 4 -nodefaults -display none \
       -serial stdio -kernel build/virt.img -device loader,file=build/vlm.bin,addr=0x80000000,force-raw=on

.PHONY: all fetch stage run test test-relocation test-uart
all: build/kernel_2712.img
fetch:
	python3 -B prepare.py fetch
build/model.h build/tokenizer.bin build/rope.bin build/vlm.bin &: prepare.py gguf_reader.py $(MODELS)
	python3 -B prepare.py
build/kernel_2712.img: $(PI) $(HEADERS) $(CAMERA)/imx708.h $(CAMERA)/focus.h build/tokenizer.bin build/rope.bin
	$(CC) $(FLAGS) $(PI) -o build/pi5.elf
	$(CROSS)objcopy -O binary build/pi5.elf $@
build/virt.img: $(SOURCES) $(HEADERS) virtual_camera.c build/tokenizer.bin build/rope.bin
	$(CC) -DVIRT -Wl,--defsym=virt=1 $(FLAGS) $(SOURCES) virtual_camera.c -o build/virt.elf
	$(CROSS)objcopy -O binary build/virt.elf $@
stage: all build/vlm.bin
	mkdir -p build/boot
	cp config.txt build/kernel_2712.img build/vlm.bin build/boot/
run: build/virt.img build/vlm.bin
	$(QEMU)
test-relocation: all
	$(CC) -Wl,--defsym=relocation_test=1 $(FLAGS) $(PI) -o build/relinked.elf
	$(CROSS)objcopy -O binary build/relinked.elf build/relinked.img
	cmp build/kernel_2712.img build/relinked.img
test: build/virt.img build/vlm.bin test-relocation test-context
	python3 test_chat.py $(QEMU)

QEMU_USER ?= qemu-aarch64
.PHONY: test-uart
test-uart:
	mkdir -p build
	$(CC) -O3 -Wall -Wextra -ffreestanding -fno-pie -no-pie -nostdlib -static \
	    -Wl,--section-start=.pcie=0x1000120000,--section-start=.debugport=0x107d001000 \
	    -Wl,--section-start=.rp1a=0x1c00000000,--section-start=.rp1b=0x1f00000000 \
	    test_uart.c -o build/test-uart
	timeout 10 $(QEMU_USER) build/test-uart

.PHONY: test-camera
test-camera:
	mkdir -p build
	$(CC) -O3 -Wall -Wextra -ffreestanding -fno-pie -no-pie -nostdlib -static \
	    -I. -Wl,--section-start=.pcie=0x1000120000 $(CAMERA)/test_camera.c $(CAMERA)/focus.c pixels.c -o build/test-camera
	timeout 10 $(QEMU_USER) build/test-camera

build/virt-sd.img: $(SOURCES) $(STORAGE) $(HEADERS) virtual_camera.c build/tokenizer.bin build/rope.bin
	$(CC) -DVIRT -DSD_TEST -Wl,--defsym=virt=1 $(FLAGS) $(SOURCES) $(STORAGE) virtual_camera.c -o build/virt-sd.elf
	$(CROSS)objcopy -O binary build/virt-sd.elf $@

.PHONY: test-sd
test-sd: build/virt-sd.img build/vlm.bin
	python3 test_sd.py qemu-system-aarch64 -M virt,highmem=off -cpu max -m 3072 -smp 4 \
	    -nodefaults -display none -serial stdio -kernel build/virt-sd.img -device sdhci-pci,addr=1

.PHONY: test-context
test-context: build/tokenizer.bin
	$(CC) -O3 -Wall -Wextra -ffreestanding -fno-pie -no-pie -nostdlib -static \
	    test_context.c chat.c -o build/test-context
	timeout 10 $(QEMU_USER) build/test-context
