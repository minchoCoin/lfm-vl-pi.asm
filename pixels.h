// SPDX-License-Identifier: MIT
#pragma once
#include "vlm.h"
enum { RAW_W=2304, RAW_H=1296, STRIDE=RAW_W*5/4 };
extern uint8_t raw[RAW_H][STRIDE];
void convert(Image *image);
