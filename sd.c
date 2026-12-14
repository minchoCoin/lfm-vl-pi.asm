// SPDX-License-Identifier: MIT
// Polling SDHCI reader. The only data commands issued are CMD17 and CMD18.
// BCM2712 SDIO1 is inside the existing 0x10_00000000 device mapping.
#include "vlm.h"
#include "sd.h"

#ifdef VIRT
#define HOST 0x10000000UL
#else
#define HOST 0x1000fff000UL
#endif
#define REG(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define SD(offset) REG(HOST + (offset))

enum {
    BLOCK=0x04, ARG=0x08, COMMAND=0x0c, RESP=0x10, FIFO=0x20, STATE=0x24,
    POWER=0x28, CLOCK=0x2c, STATUS=0x30, ENABLE=0x34, SIGNAL=0x38,
    CMD_DONE=1, DATA_DONE=2, READ_READY=32, FAILED=0xffff8000u,
    R1=0x1a, R1B=0x1b, R2=0x09, R3=0x02, DATA=0x20
};
static unsigned last_cmd, last_status;
static int single_only;

static void delay_ms(unsigned ms) {
    uint64_t start=ticks(), duration=timer_hz()*ms/1000;
    while (ticks()-start < duration) {}
}

static int wait_bits(unsigned reg, unsigned mask, unsigned bits) {
    uint64_t start=ticks(), timeout=timer_hz();
    do {
        last_status=SD(reg);
        if ((last_status & mask)==bits) return 1;
    } while (ticks()-start < timeout);
    return 0;
}

static int event(unsigned bit) {
    uint64_t start=ticks(), timeout=timer_hz()*2;
    do {
        unsigned status=SD(STATUS);
        if (status & FAILED) { last_status=status; return 0; }
        if (status & bit) { SD(STATUS)=bit; return 1; }
    } while (ticks()-start < timeout);
    last_status=SD(STATUS);
    return 0;
}

static int command(unsigned cmd, unsigned arg, unsigned response, unsigned blocks) {
    last_cmd=cmd;
    if (!wait_bits(STATE,3,0)) return 0;
    SD(STATUS)=0xffffffff;
    unsigned transfer=0;
    if (blocks) {
        SD(BLOCK)=(blocks<<16)|512;
        // Read, block count enabled. Use automatic CMD12 for a multi-block read.
        transfer=blocks>1 ? 0x36 : 0x12;
    }
    SD(ARG)=arg;
    SD(COMMAND)=(cmd<<24)|(response<<16)|transfer;
    if (!event(CMD_DONE)) return 0;
    if (response==R1B && !event(DATA_DONE)) return 0;
    return 1;
}

static int clock_rate(unsigned half_divisor) {
    SD(CLOCK)=0;
    SD(CLOCK)=(12<<16)|(half_divisor<<8)|1;
    if (!wait_bits(CLOCK,2,2)) return 0;
    SD(CLOCK)|=4;
    delay_ms(2);
    return 1;
}

static int init_card(void) {
    last_cmd=0;
    SD(CLOCK)=1<<24;
    if (!wait_bits(CLOCK,7<<24,0)) return 0;
#ifndef VIRT
    // Select SD pins and assert the active-low card-detect override.
    SD(0x444)=(SD(0x444)&~3u)|2;
    SD(0x400)=(SD(0x400)&~(1u<<30))|(1u<<31);
#endif
    SD(POWER)=0xf00;
    delay_ms(10);
    SD(SIGNAL)=0;
    SD(ENABLE)=0xffff01ff;
    // Pi SDIO1 has a 200 MHz source. Enumerate at 400 kHz.
    if (!clock_rate(250) || !command(0,0,0,0)) return 0;
    if (!command(8,0x1aa,R1,0) || (SD(RESP)&0xfff)!=0x1aa) return 0;
    uint64_t start=ticks(), limit=timer_hz()*3;
    for (;;) {
        if (!command(55,0,R1,0) || !command(41,0x40ff8000,R3,0)) return 0;
        uint32_t ocr=SD(RESP);
        if (ocr & 0x80000000) {
            if (!(ocr & 0x40000000)) { print("SD: use an SDHC or SDXC card.\n"); return 0; }
            break;
        }
        if (ticks()-start > limit) return 0;
        delay_ms(10);
    }
    if (!command(2,0,R2,0) || !command(3,0,R1,0)) return 0;
    unsigned rca=SD(RESP)&0xffff0000;
    if (!rca || !command(7,rca,R1B,0)) return 0;
    if (!command(55,rca,R1,0) || !command(6,2,R1,0)) return 0;
    SD(POWER)|=2; // 4-bit data path
    return clock_rate(4); // 25 MHz, standard speed
}

static int transfer(uint32_t lba,unsigned sectors,uint32_t *dst) {
    if (!command(sectors==1 ? 17 : 18,lba,R1|DATA,sectors)) return 0;
    for (unsigned i=0;i<sectors;i++) {
        if (!event(READ_READY)) return 0;
        for (int j=0;j<128;j++) *dst++=SD(FIFO);
    }
    return event(DATA_DONE);
}

static void report(void) {
    print("SD: CMD"); print_uint(last_cmd);
    print(" status="); print_uint(last_status); print("\n");
}

int sd_init(void) {
#ifdef VIRT
    // QEMU virt,highmem=off with sdhci-pci at 00:01.0.
    uintptr_t cfg=0x3f008000;
    if (REG(cfg)!=0x00071b36) { print("SD: missing QEMU SDHCI.\n"); return 0; }
    REG(cfg+16)=HOST;
    REG(cfg+4)=2;
#else
    // Prefer the card already selected by the firmware, including any
    // negotiated UHS voltage and timing. Re-enumerate if the probe fails.
    if ((SD(CLOCK)&3)==3 && (SD(POWER)&0x100)) {
        SD(SIGNAL)=0;
        SD(ENABLE)=0xffff01ff;
        SD(CLOCK)|=4;
        uint32_t probe[128];
        if (transfer(0,1,probe)) return 1;
    }
#endif
    if (init_card()) return 1;
    report();
    return 0;
}

int sd_read(uint32_t lba,unsigned sectors,void *dst) {
    uint32_t *out=dst;
    if (!sectors || sectors>256 || lba>UINT32_MAX-(sectors-1)) return 0;
    if (!single_only && transfer(lba,sectors,out)) return 1;
    if (!single_only) {
        report();
        print("SD: retrying in single-block mode.\n");
        single_only=1;
        if (!init_card()) { report(); return 0; }
    }
    for (unsigned i=0;i<sectors;i++) {
        if (!transfer(lba+i,1,out+128*i)) { report(); return 0; }
    }
    return 1;
}
