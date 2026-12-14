// SPDX-License-Identifier: GPL-2.0-only
// Single-shot autofocus for the standard IMX708 and DW9817.
// See THIRD_PARTY.md for the metadata format and lens calibration references.
#include "focus.h"

_Alignas(64) uint8_t embedded[META_BYTES];
enum { PDAF_COLS=16, PDAF_ROWS=12, CELL_BYTES=5, GRID_OFFSET=2*STRIDE+10 };
_Static_assert(GRID_OFFSET+PDAF_ROWS*PDAF_COLS*CELL_BYTES <= META_BYTES,
               "IMX708 PDAF grid exceeds embedded buffer");

static int magnitude(int n) { return n<0 ? -n : n; }

// RAW10 mode: line 3 has two header cells followed by a 16x12 grid.
// Each cell starts with an unsigned 11-bit confidence and signed 11-bit phase.
static int read_phase(int *phase) {
    const uint8_t *header=embedded+2*STRIDE;
    if (header[0] || header[1]>=64) return 0;
    // Use the middle half of each axis, rejecting isolated and contradictory
    // measurements so that two different subject depths don't imply a lock.
    int total=0, sum=0, count=0, phases[48], weights[48];
    for (int y=3;y<9;y++) for (int x=4;x<12;x++) {
        const uint8_t *p=embedded+GRID_OFFSET+CELL_BYTES*(y*PDAF_COLS+x);
        unsigned bits=((unsigned)p[0]<<16) | (p[1]<<8) | p[2];
        int confidence=bits>>13;
        if (confidence<16) continue;
        int value=(bits>>2)&2047;
        if (value>=1024) value-=2048;
        int w=confidence>512 ? 512 : confidence;
        weights[count]=w;
        phases[count++]=value;
        total+=w;
        sum+=w*value;
    }
    if (count<6 || total<48*16) return 0;
    int mean=sum/total, spread=0;
    for (int i=0;i<count;i++) spread+=weights[i]*magnitude(phases[i]-mean);
    if (spread>total*(16+magnitude(mean)/2)) return 0;
    *phase=mean;
    return 1;
}

static int green(int y,int x) {
    // Most significant eight bits of the two greens in one RGGB cell.
    int i=5*(x/4)+x%4;
    return raw[y][i+1]+raw[y+1][i];
}

static uint64_t contrast(void) {
    // Compare same-colour sites across two Bayer cells. Suppress weak
    // gradients to reduce bias from noise in dark areas.
    uint64_t score=0;
    for (int y=RAW_H/4;y<3*RAW_H/4;y+=6)
        for (int x=RAW_W/4;x<3*RAW_W/4;x+=6) {
            int dx=magnitude(green(y,x+2)-green(y,x-2))-8;
            int dy=magnitude(green(y+2,x)-green(y-2,x))-8;
            if (dx>0) score+=dx*dx;
            if (dy>0) score+=dy*dy;
        }
    return score;
}

static int contrast_scan(FocusSample sample) {
    uint64_t peak=0, floor=UINT64_MAX;
    int best=LENS_DEFAULT;
    // Normal range 0..12 dioptres, first at 1 D, then 0.25 D spacing.
    for (int pass=0;pass<2;pass++) {
        int first=pass ? best-24 : LENS_FAR;
        int last=pass ? best+24 : LENS_NEAR;
        for (int pos=first;pos<=last;pos+=pass ? 8 : 32) {
            if (pos<LENS_FAR || pos>LENS_NEAR || (pass && pos==first+24)) continue;
            if (!sample(pos,0)) return 0;
            uint64_t value=contrast();
            if (value>peak) { best=pos; peak=value; }
            if (value<floor) floor=value;
        }
        if (!pass && peak-floor<=peak/20) {
            print("CDAF inconclusive, using default. ");
            return LENS_DEFAULT;
        }
    }
    return best;
}

int focus_capture(FocusSample sample) {
    int pos=LENS_DEFAULT, stable=0, misses=0;
    // Sensor calibration: -0.016 dioptres per phase unit, 32 DAC codes/D.
    // Bound both lens travel per measurement and total focusing time.
    for (int attempt=0;attempt<14;attempt++) {
        int result=sample(pos,1), phase;
        if (result==FRAME_FAILED) return 0;
        if (result!=FRAME_WITH_META || !read_phase(&phase)) {
            stable=0;
            if (++misses<2) continue;
            print(result==FRAME_WITH_META ? "PDAF low confidence. " : "PDAF metadata missing. ");
            break;
        }
        misses=0;
        if (magnitude(phase)<=8) {
            if (++stable<2) continue;
            print("AF PDAF lens="); print_uint(pos); print(". ");
            return sample(pos,0)!=FRAME_FAILED;
        }
        stable=0;
        int step=-(phase*512)/1000;
        if (step>48) step=48;
        if (step< -48) step=-48;
        int next=pos+step;
        if (next<LENS_FAR) next=LENS_FAR;
        if (next>LENS_NEAR) next=LENS_NEAR;
        if (next==pos) break;
        pos=next;
    }
    print("AF CDAF scanning. ");
    pos=contrast_scan(sample);
    if (!pos) return 0;
    print("CDAF lens="); print_uint(pos); print(". ");
    return sample(pos,0)!=FRAME_FAILED;
}
