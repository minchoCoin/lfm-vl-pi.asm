// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

int sd_init(void);
int sd_read(uint32_t lba, unsigned sectors, void *dst);
int load_bundle(void *dst, uint32_t expected);
