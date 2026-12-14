// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef VIRT
#define MODEL ((const uint8_t *)0x80000000UL)
#else
#define MODEL ((const uint8_t *)0x40000000UL)
#endif
enum { CORES=4, CTX=4096, DIM=2048, FF=7680, VD=1024, VF=2560, KV=512,
       WIDTH=352, HEIGHT=192, GRID=WIDTH/16, PATCHES=GRID*(HEIGHT/16),
       VIS=PATCHES/4, MAX_IMAGES=8, LIMIT=1024, REPLY=256,
       BOS=124894, EOT=124895, START=124899, END=124900, NORMAL=124893, IMAGE_BASE=128000 };
typedef struct { uint8_t rgb[HEIGHT][WIDTH][3]; } Image;
typedef void (*Task)(unsigned core, void *data);
void parallel(Task task, void *data);
uint64_t ticks(void);
uint64_t timer_hz(void);
void uart_init(void);
uintptr_t rp1_base(void);
int poll_byte(void);
void write_byte(unsigned char c);
void print(const char *s);
void print_uint(uint64_t n);
int verify_model(void);
size_t memory_bytes(void);
int capture(Image *image);
void vision(const Image *image, unsigned slot);
int context_used(void);
void reset_context(void);
void finish_turn(void);
unsigned prefill(const unsigned *ids, int n);
unsigned generate(unsigned token);
void chat(void);
