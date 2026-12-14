// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "pixels.h"

// Upper bound for five packed sensor lines at the full sensor width.
enum { META_BYTES=5*5760, LENS_FAR=445, LENS_DEFAULT=477, LENS_NEAR=829 };
extern uint8_t embedded[META_BYTES];

// Each sample overwrites raw. Only a fresh final sample reaches convert().
enum { FRAME_FAILED, FRAME_RAW, FRAME_WITH_META };
typedef int (*FocusSample)(int position, int request_metadata);
int focus_capture(FocusSample sample);
