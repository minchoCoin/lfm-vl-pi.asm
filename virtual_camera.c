// SPDX-License-Identifier: MIT
// Only linked for QEMU. Alternating colors exercise ordering without camera hardware.
#include "pixels.h"
int capture(Image *image) {
    static unsigned blue;
    // Packed CSI-2 RAW10, 64 black and 1023 saturated. Exercise the same
    // Bayer processing as the Pi before any image enters the queue.
    for (int y=0;y<RAW_H;y++) for (int x=0;x<STRIDE;x+=5) {
        uint8_t *p=&raw[y][x];
        p[0]=p[2]=!blue && !(y&1) ? 255 : 16;
        p[1]=p[3]= blue &&  (y&1) ? 255 : 16;
        p[4]=(y&1) ? (blue ? 0xcc : 0) : (blue ? 0 : 0x33);
    }
    convert(image);
    for (int y=0;y<HEIGHT;y++) for (int x=0;x<WIDTH;x++)
        for (int c=0;c<3;c++)
            if (image->rgb[y][x][c] != (c==2*(int)blue ? 255 : 0)) return 0;
    print(blue ? "[QEMU blue] " : "[QEMU red] ");
    blue^=1;
    return 1;
}
