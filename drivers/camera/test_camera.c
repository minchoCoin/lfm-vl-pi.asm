// SPDX-License-Identifier: GPL-2.0-only
// Standalone AArch64 user-mode test. Emulate the MMIO pages, not the sensor.
#include "camera.c"

uint32_t controller[0xa000/4] __attribute__((section(".pcie")));
static uint32_t window[0x130000/4];
static uint64_t clock_ticks;
uintptr_t rp1_base(void) { return (uintptr_t)window; }
uint64_t ticks(void) { return ++clock_ticks; }
uint64_t timer_hz(void) { return 1000000; }
void print(const char *s) { (void)s; }
void print_uint(uint64_t n) { (void)n; }

static void finish(int result) {
    register long x0 __asm__("x0") = result;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" :: "r"(x0), "r"(x8));
    __builtin_unreachable();
}
#define CHECK(expr) do { if (!(expr)) finish(__LINE__); } while (0)
// Model a lens with a known focus point. Generate IMX708 packed sensor
// metadata independently from the parser, plus a variable-contrast target.
enum { NEAR, FAR, WEAK, CONFLICT, MALFORMED, NO_META, FLAT, STUCK, FAILED };
static int scene, goal, measured, images, last_pos;
static int synthetic_sample(int pos,int metadata) {
    CHECK(pos>=LENS_FAR && pos<=LENS_NEAR);
    last_pos=pos;
    if (metadata) {
        measured++;
        if (scene==FAILED) return FRAME_FAILED;
        if (scene==NO_META) return FRAME_RAW;
        uint8_t *line=embedded+5760;
        line[0]=scene==MALFORMED;
        line[1]=0;
        for (int i=0;i<192;i++) {
            int phase=2*(pos-goal);
            if (scene==STUCK) phase=measured%2 ? -100 : 100;
            if (scene==CONFLICT) phase=i%2 ? -128 : 128;
            unsigned encoded=(unsigned)phase&2047;
            unsigned confidence=(scene==WEAK || scene==FLAT) ? 15 : 128;
            uint8_t *cell=line+10+i*5;
            cell[0]=confidence>>3;
            cell[1]=(confidence<<5)|(encoded>>6);
            cell[2]=encoded<<2;
        }
        return FRAME_WITH_META;
    }
    images++;
    int distance=pos>goal ? pos-goal : goal-pos;
    int amplitude=scene==FLAT || distance>=128 ? 0 : 128-distance;
    for (int y=RAW_H/4-2;y<=3*RAW_H/4+2;y+=2)
        for (int x=RAW_W/4-2;x<=3*RAW_W/4+2;x+=2) {
            int at=x/4*5+x%4;
            uint8_t level=32+((x/4)&1)*amplitude;
            raw[y][at+1]=level;
            raw[y+1][at]=level;
        }
    return FRAME_RAW;
}

static void test_focus(void) {
    for (scene=NEAR;scene<=FAILED;scene++) {
        measured=images=0;
        goal=scene==FAR ? LENS_FAR : 597;
        int ok=focus_capture(synthetic_sample);
        if (scene==FAILED) {
            CHECK(!ok && images==0);
        } else if (scene==NEAR || scene==FAR) {
            CHECK(ok && measured>=3 && measured<=14 && images==1);
            CHECK(last_pos>=goal-4 && last_pos<=goal+4);
        } else {
            CHECK(ok && measured==(scene==STUCK ? 14 : 2));
            CHECK(images==(scene==FLAT ? 14 : 20));
            CHECK(last_pos==(scene==FLAT ? LENS_DEFAULT : goal));
        }
    }
}

void _start(void) {
    test_focus();
    base=rp1_base();
    CHECK(!enable_dma());
    PCI(0x4068)=0x30;
    CHECK(!enable_dma() && PCI(0x18)==0);
    PCI(0x8000)=0x00011de4;
    CHECK(enable_dma());
    CHECK(PCI(0x18)==0x010100);
    CHECK(PCI(0x4038)==16 && PCI(0x4034)==13 && PCI(0x9000)==1<<20);
    CHECK((PCI(0x8004)&6)==6);
    // Firmware uses BAR2 for an unrelated mapping. Do not overwrite it.
    PCI(0x4034)=17;
    PCI(0x4038)=0;
    PCI(0x40b8)=0x1f;
    PCI(0x18)=0x020200;
    CHECK(enable_dma() && PCI(0x9000)==2<<20);
    CHECK(PCI(0x4038)==0 && PCI(0x4034)==17 && PCI(0x40b8)==0x1f);
    CHECK(PCI(0x40d4)==13 && PCI(0x40d8)==16 && PCI(0x410c)==1);
    // Reuse a nonzero CPU remap on a different RP1 bus address.
    PCI(0x40d8)=17;
    PCI(0x410c)=0x400001;
    CHECK(enable_dma());
    arm_buffer(1);
    uint64_t mapped=(((uint64_t)CSI(0x3c)<<32)|CSI(0x2c))<<4;
    CHECK(mapped==0x1100000000ULL+(uintptr_t)raw-0x400000);
    // An incompatible 64 GiB window occupies the complete RP1 DMA range.
    PCI(0x40d8)=16;
    PCI(0x40d4)=21;
    PCI(0x410c)=0x10000001;
    CHECK(!enable_dma() && PCI(0x410c)==0x10000001);
    // A smaller occupied range at the bottom and a high mapping near the
    // end leave room between them. The frame must skip both mappings.
    PCI(0x40d4)=13;
    PCI(0x40dc)=0xf000000d;
    PCI(0x40e0)=31;
    PCI(0x4114)=0x10000001;
    CHECK(enable_dma() && frame_bus==0x1010000000ULL+(uintptr_t)raw);
    CHECK(PCI(0x40e4)==0x1000000d && PCI(0x40e8)==16);
    PCI(0x40e4)=0;
    PCI(0x40dc)=0;
    PCI(0x40d4)=21;
    PCI(0x410c)=1;
    CHECK(enable_dma());
    power_on();
    CHECK(RP(0xd8004)==5 && RP(0xd8024)==3 && RP(0xd802c)==3);
    CHECK(RP(0xea004)==1 && RP(0xea000)==1);
    start_phy();
    CHECK(PHY(4)==1 && PHY(0x44)==1 && PHY(0x54)==0x14);
    CHECK(CFG(4)==1 && RP(0x180c8)==2);
    arm_buffer(1);
    uint64_t addr=(((uint64_t)CSI(0x3c)<<32)|CSI(0x2c))<<4;
    CHECK(addr==0x1000000000ULL+(uintptr_t)raw);
    uint64_t stats=(((uint64_t)CSI(0x7c)<<32)|CSI(0x6c))<<4;
    CHECK(stats==DMA_BASE+(uintptr_t)embedded);
    CHECK(CSI(0x70)==0 && CSI(0x74)==META_BYTES/16 && !CSI(0x80));
    CHECK((CSI(0x68)&(1u<<30)) && ((CSI(0x68)>>7)&63)==0x12);
    stop_channel(0x40);
    arm_buffer(0);
    CHECK(CSI(0x68)==8 && !CSI(0x6c));
    CHECK(CSI(0x30)==180 && CSI(0x34)==180*1296);
    CHECK((CSI(0x28)&17)==1 && ((CSI(0x28)>>7)&63)==0x2b);
    CHECK(CSI(0x40)==((1296u<<16)|2304u));
    // The enable-status bit never rises. The transaction must time out
    // without starting DMA or touching the destination image.
    static Image im;
    im.rgb[0][0][0]=42;
    CHECK(!capture(&im));
    CHECK(im.rgb[0][0][0]==42 && RP(0xeb000)==1);
    // A DMA error must still attempt the independent I2C sensor probe.
    PCI(0x8000)=0xffffffff;
    I2C(4)=0;
    CSI(0x28)=0;
    CHECK(!capture(&im));
    CHECK(I2C(4)==0x1a && !CSI(0x28) && im.rgb[0][0][0]==42);
    finish(0);
}
