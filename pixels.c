// SPDX-License-Identifier: MIT
#include "pixels.h"

_Alignas(64) uint8_t raw[RAW_H][STRIDE];

static unsigned sample(int y,int x) {
    const uint8_t *p=&raw[y][x/4*5];
    return (p[x%4]<<2) | ((p[4]>>(2*(x%4)))&3);
}

// Average complete RGGB cells before downsampling. The sensor is mounted
// upside down. Subtract its black pedestal and apply a simple display gamma.
void convert(Image *image) {
    for (int y=0;y<HEIGHT;y++) for (int x=0;x<WIDTH;x++) {
        int sum[3]={0}, cells=0;
        for (int j=y*(RAW_H/2)/HEIGHT;j<(y+1)*(RAW_H/2)/HEIGHT;j++)
            for (int i=x*(RAW_W/2)/WIDTH;i<(x+1)*(RAW_W/2)/WIDTH;i++) {
                sum[0]+=2*sample(2*j,2*i);
                sum[1]+=sample(2*j,2*i+1)+sample(2*j+1,2*i);
                sum[2]+=2*sample(2*j+1,2*i+1);
                cells++;
            }
        for (int c=0;c<3;c++) {
            float level=(sum[c]/(2.f*cells)-64)/959.f;
            level*=c==0 ? 1.9f : c==2 ? 1.6f : 1.f;
            level=level<0 ? 0 : level>1 ? 1 : level;
            image->rgb[HEIGHT-1-y][WIDTH-1-x][c]=255*__builtin_sqrtf(level)+0.5f;
        }
    }
}

