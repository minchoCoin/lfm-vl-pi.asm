// SPDX-License-Identifier: GPL-2.0-only
// Copyright (C) 2021 - Raspberry Pi Ltd.
// Copyright (C) 2021-2022 - Raspberry Pi Ltd.
// Copyright (C) 2022, Raspberry Pi Ltd
// Copyright (C) 2020 Raspberry Pi Ltd
// Modified 2026-12-14 for this project. The Raspberry Pi Linux rp1_cfe and
// IMX708 sequences now use bare-metal MMIO, polling and one-shot image
// and embedded-data transfers during an autofocus burst.
// See THIRD_PARTY.md for the upstream files and revision.
#include "pixels.h"
#include "imx708.h"
#include "focus.h"

static uintptr_t base;
#define REG(addr) (*(volatile uint32_t *)(uintptr_t)(addr))
#define RP(x) REG(base+(x))
#define PCI(x) REG(0x1000120000UL+(x))
#define I2C(x) RP(0x88000+(x))
#define CSI(x) RP(0x110000+(x))
#define PHY(x) RP(0x114000+(x))
#define CFG(x) RP(0x120000+(x))

static void delay(unsigned us) {
    uint64_t start=ticks(), interval=timer_hz()*us/1000000;
    while (ticks()-start < interval) {}
}
static int wait_for(volatile uint32_t *p, unsigned mask, unsigned value, unsigned ms) {
    uint64_t start=ticks(), timeout=timer_hz()*ms/1000;
    do {
        if ((*p & mask)==value) return 1;
    } while (ticks()-start < timeout);
    return 0;
}

// BCM2712 has ten inbound windows. Keep the firmware's outbound UART
// mapping intact and use the RP1-to-PCIe address range from the Pi 5 DT.
#define DMA_BASE 0x1000000000ULL
#define DMA_END  0x2000000000ULL
static uint64_t frame_bus, meta_bus;

static unsigned bar_reg(unsigned n) {
    return n<=3 ? 0x402c+8*(n-1) : 0x40d4+8*(n-4);
}
static unsigned remap_reg(unsigned n) {
    return n<=3 ? 0x40ac+8*(n-1) : 0x410c+8*(n-4);
}

static int map_frame(void) {
    uintptr_t frame=(uintptr_t)raw, meta=(uintptr_t)embedded;
    // The linker keeps the kernel and its complete RAW buffer below 256 MiB.
    const uint64_t span=1ULL<<28;
    if (frame+sizeof raw>span || meta+META_BYTES>span) return 0;
    unsigned spare=0;
    // One bit per aligned 256 MiB region in the RP1 DMA aperture.
    uint64_t occupied[4]={0};
    for (unsigned n=1;n<=10;n++) {
        unsigned bar=bar_reg(n), remap=remap_reg(n);
        unsigned lo=PCI(bar), code=lo&31;
        if (!code) {
            // Reserve BAR1 and BAR3 for the RP1 peripherals and MSI.
            if (!spare && n!=1 && n!=3) spare=n;
            continue;
        }
        if (code>21 && code<28) {
            print("CAM0: unknown inbound BAR size, BAR="); print_uint(n);
            print(" code="); print_uint(code); print(". ");
            return 0;
        }
        uint64_t size=1ULL<<(code>=28 ? code-16 : code+15);
        uint64_t bus=((uint64_t)PCI(bar+4)<<32) | (lo&~4095u);
        uint64_t cpu=((uint64_t)PCI(remap+4)<<32) | (PCI(remap)&~4095u);
        if (bus>=DMA_END || bus+size<=DMA_BASE) continue;
        if (cpu<=frame && frame-cpu+sizeof raw<=size &&
            cpu<=meta && meta-cpu+META_BYTES<=size) {
            uint64_t addr=bus+(frame-cpu);
            uint64_t stats=bus+(meta-cpu);
            if (addr>=DMA_BASE && addr+sizeof raw<=DMA_END &&
                stats>=DMA_BASE && stats+META_BYTES<=DMA_END) {
                PCI(remap)|=1;
                if (!(PCI(remap)&1)) {
                    print("CAM0: cannot enable inbound BAR="); print_uint(n); print(". ");
                    return 0;
                }
                frame_bus=addr;
                meta_bus=stats;
                return 1;
            }
        }
        // Skip occupied space, even when the firmware disabled UBUS access.
        unsigned first=bus>DMA_BASE ? (bus-DMA_BASE)/span : 0;
        for (unsigned i=first;i<256 && DMA_BASE+i*span<bus+size;i++)
            occupied[i/64]|=1ULL<<(i%64);
    }
    unsigned slot=0;
    while (slot<256 && (occupied[slot/64]&(1ULL<<(slot%64)))) slot++;
    if (!spare || slot==256) {
        print("CAM0: no free inbound range. ");
        return 0;
    }
    uint64_t candidate=DMA_BASE+span*slot;
    unsigned bar=bar_reg(spare), remap=remap_reg(spare);
    PCI(remap)=0;
    PCI(remap+4)=0;
    PCI(bar+4)=candidate>>32;
    PCI(bar)=(uint32_t)candidate | 13; // 2^(13+15) bytes
    PCI(remap)=1;
    if (PCI(bar)!=((uint32_t)candidate|13) || PCI(bar+4)!=(candidate>>32) ||
        (PCI(remap)&0xfffff001u)!=1 || PCI(remap+4)!=0) {
        PCI(remap)=0;
        PCI(bar)=0;
        print("CAM0: inbound BAR readback failed, BAR="); print_uint(spare); print(". ");
        return 0;
    }
    frame_bus=candidate+frame;
    meta_bus=candidate+meta;
    return 1;
}

static int enable_dma(void) {
    unsigned buses=PCI(0x18), bus=(buses>>8)&255;
    // A direct link with no assigned bus numbers can use bus 1. Leave
    // firmware-assigned bus numbers alone and undo a failed probe.
    int assign=!(buses&0xffffff) && (PCI(0x4068)&0x30)==0x30;
    if (assign) {
        PCI(0x18)=buses|0x010100;
        bus=(PCI(0x18)>>8)&255;
    }
    if (!bus) {
        if (assign) PCI(0x18)=buses;
        print("CAM0: no PCIe secondary bus, buses="); print_uint(buses); print(". ");
        return 0;
    }
    PCI(0x9000)=bus<<20;
    unsigned id=PCI(0x8000);
    if (id!=0x00011de4) {
        if (assign) PCI(0x18)=buses;
        print("CAM0: unexpected RP1 PCI ID="); print_uint(id);
        print(" bus="); print_uint(bus); print(". ");
        return 0;
    }
    if (!map_frame()) return 0;
    PCI(0x4008)|=1u<<12;
    PCI(4)=(PCI(4)&0xffff)|6;
    PCI(0x8004)=(PCI(0x8004)&0xffff)|6;
    if ((PCI(4)&6)!=6 || (PCI(0x8004)&6)!=6) {
        print("CAM0: PCIe bus mastering failed, RC="); print_uint(PCI(4)&0xffff);
        print(" RP1="); print_uint(PCI(0x8004)&0xffff); print(". ");
        return 0;
    }
    return 1;
}

// GPIO34 is CAM0 power. GPIO38/39 are SDA6/SCL6, ALT3, all in bank 2.
static void power_on(void) {
    RP(0xeb000)=1;
    RP(0xea004)=1;
    RP(0xd8004)=5;
    RP(0xf8004)=0x52;
    delay(31000);
    RP(0xea000)=1;
    delay(75000);
    for (unsigned i=4;i<=5;i++) {
        RP(0xf8004+i*4)=0x7a;
        RP(0xd8004+i*8)=3;
    }
}

// DesignWare I2C6, 100 kHz from clk_sys at 200 MHz. A transaction
// contains at most four commands and fits entirely in the TX FIFO.
static int transaction(unsigned address, const uint8_t *data, int n, int reads) {
    I2C(0x6c)=0;
    if (!wait_for(&I2C(0x9c),1,0,10)) return -1;
    I2C(0)=0x63; // master, standard speed, repeated start, no slave
    I2C(4)=address;
    I2C(0x14)=950;
    I2C(0x18)=1050;
    I2C(0x30)=0;
    (void)I2C(0x40);
    I2C(0x6c)=1;
    if (!wait_for(&I2C(0x9c),1,1,10)) return -1;
    for (int i=0;i<n;i++) I2C(0x10)=data[i] | ((!reads && i+1==n) ? 0x200 : 0);
    for (int i=0;i<reads;i++)
        I2C(0x10)=0x100 | (i==0 ? 0x400 : 0) | (i+1==reads ? 0x200 : 0);
    int value=0;
    if (!wait_for(&I2C(0x34),1<<9,1<<9,25) || (I2C(0x34)&(1<<6)) ||
        I2C(0x78)!=(unsigned)reads) value=-1;
    else for (int i=0;i<reads;i++) value=value*256+(I2C(0x10)&255);
    I2C(0x6c)=0;
    return value;
}
static int sensor_write(unsigned reg,unsigned value) {
    uint8_t bytes[]={reg>>8,reg,value};
    return transaction(0x1a,bytes,3,0)==0;
}
static int sensor_read(unsigned reg,int n) {
    uint8_t bytes[]={reg>>8,reg};
    return transaction(0x1a,bytes,2,n);
}

static int configure(void) {
    for (unsigned i=0;i<sizeof sensor_init/sizeof *sensor_init;i++)
        if (!sensor_write(sensor_init[i].reg,sensor_init[i].value)) return 0;
    if (sensor_read(0x7b10,1)==0x40) {
        const uint8_t gain[]={76,76,76,70,62,57,54,54,54};
        for (int i=0;i<54;i++)
            if (!sensor_write(0x7b10+i,gain[i%9]) ||
                !sensor_write(0x7c00+i,gain[8-i%9])) return 0;
    }
    // Fixed 10 ms exposure and 2x analogue gain, about 30 fps.
    if (!sensor_write(0x101,0) || !sensor_write(0x340,9) || !sensor_write(0x341,190) ||
        !sensor_write(0x202,2) || !sensor_write(0x203,236) ||
        !sensor_write(0x204,2) || !sensor_write(0x205,0)) return 0;
    return 1;
}

// DW9817 status must be idle before each 10-bit position command.
static int lens_position(int pos) {
    const uint8_t status=5;
    for (int i=0;i<10;i++) {
        int busy=transaction(12,&status,1,1);
        if (busy<0) return 0;
        if (!busy) {
            const uint8_t set[]={3,(uint8_t)(pos>>8),(uint8_t)pos};
            return transaction(12,set,3,0)==0;
        }
        delay(1000);
    }
    return 0;
}

static void start_phy(void) {
    RP(0x180c8)=2; // 50 MHz XOSC / 2
    RP(0x180c4)=1<<11;
    delay(20);
    CFG(4)=1; // route MIPI0 to the CSI receiver
    CFG(0x2c)=0;
    PHY(8)=0; PHY(4)=1; // two lanes
    PHY(0x44)=0; PHY(0x40)=0;
    PHY(0x50)=2; PHY(0x54)=0; PHY(0x50)=3;
    delay(20);
    PHY(0x50)=2;
    delay(20);
    // Test interface address 0x44, HSFREQRANGE 0x0a for 900 Mbit/s.
    PHY(0x54)=0x44; PHY(0x54)=0x10044;
    PHY(0x50)=0; PHY(0x54)=0x44;
    PHY(0x54)=0x14; PHY(0x50)=2;
    delay(10);
    PHY(0x40)=1; delay(10);
    PHY(0x44)=1; PHY(8)=0xffffffff;
    delay(50);
}

static void cache_sync(void *buffer,size_t bytes,int before) {
    for (uintptr_t p=(uintptr_t)buffer;p<(uintptr_t)buffer+bytes;p+=64) {
        if (before) __asm__ volatile("dc civac,%0"::"r"(p):"memory");
        else __asm__ volatile("dc ivac,%0"::"r"(p):"memory");
    }
    __asm__ volatile("dsb sy":::"memory");
}

static void arm_channel(unsigned offset,unsigned dt,uint64_t addr,
                        unsigned bytes,unsigned stride,unsigned shape) {
    CSI(offset+0x28)=0;
    CSI(offset+0x38)=0;
    CSI(offset+0x40)=shape;
    // VC0, one-shot, line packing, FS and FE_ACK. Channel 1 packs bytes
    // contiguously so embedded scanlines have no artificial row padding.
    CSI(offset+0x28)=(offset ? 1u<<30 : 0)|(1u<<29)|(1<<15)|(1<<13)|(dt<<7)|1;
    CSI(offset+0x34)=bytes/16;
    CSI(offset+0x30)=stride/16;
    CSI(offset+0x3c)=addr>>36;
    CSI(offset+0x2c)=(uint32_t)(addr>>4); // commits the buffer registers
}

static void arm_buffer(int metadata) {
    CSI(0)=0xffffffff;
    if (metadata) arm_channel(0x40,0x12,meta_bus,META_BYTES,0,0);
    arm_channel(0,0x2b,frame_bus,sizeof raw,STRIDE,(RAW_H<<16)|RAW_W);
    (void)CSI(0x28);
}

static void stop_channel(unsigned offset) {
    CSI(offset+0x28)=8;
    CSI(offset+0x2c)=0;
    CSI(offset+0x2c)=0;
    (void)CSI(offset+0x28);
}

static int current_lens;
static int sample_frame(int pos,int metadata) {
    if (current_lens!=pos) {
        if (!lens_position(pos)) {
            print("CAM0: lens position write failed. ");
            return FRAME_FAILED;
        }
        current_lens=pos;
        // Allow the lens to settle, then discard exposures taken during the
        // move. PDAF embedded in a frame can describe an earlier exposure.
        delay(metadata ? 120000 : 65000);
    }
    uint8_t *tail=raw[RAW_H-1]+STRIDE-64;
    for (int i=0;i<64;i++) tail[i]=i^0xa5;
    cache_sync(raw,sizeof raw,1);
    if (metadata) {
        // Missing or short metadata must never reuse a previous phase grid.
        for (unsigned i=0;i<META_BYTES;i++) embedded[i]=0;
        cache_sync(embedded,META_BYTES,1);
    }
    arm_buffer(metadata);
    int ok=wait_for(&CSI(0),1<<8,1<<8,1000);
    int got_meta=metadata && ok && wait_for(&CSI(0),1<<9,1<<9,40);
    unsigned status=CSI(0);
    stop_channel(0);
    if (metadata) stop_channel(0x40);
    cache_sync(raw,sizeof raw,0);
    if (metadata) cache_sync(embedded,META_BYTES,0);
    int changed=0;
    for (int i=0;i<64;i++) changed|=tail[i]^(i^0xa5);
    // Overflows are global to the receiver. Discard a questionable phase
    // trial and allow a raw-only scan. Never accept such a frame as a photo.
    if (metadata && ok && changed && (status & (7u<<20))) return FRAME_RAW;
    if (!ok || !changed || (status & (7u<<20))) {
        print("CAM0: CSI status="); print_uint(status);
        print(" PHY stopstate="); print_uint(PHY(0x4c)); print(". ");
        return FRAME_FAILED;
    }
    return got_meta ? FRAME_WITH_META : FRAME_RAW;
}

static int snapshot(void) {
    const uint8_t wake[]={2,0};
    int lens=transaction(12,wake,2,0)==0;
    delay(1000);
    if (lens) lens=lens_position(LENS_DEFAULT);
    current_lens=LENS_DEFAULT;
    start_phy();
    CSI(0x20)=0;
    CSI(0x24)=1;
    // Stream throughout the search. Each trial arms fresh one-shot DMA
    // buffers. Unarmed frames are discarded by the receiver.
    int ok=sensor_write(0x100,1);
    if (ok) {
        delay(170000);
        if (lens) ok=focus_capture(sample_frame);
        else {
            print("CAM0: lens unavailable, AF skipped. ");
            ok=sample_frame(current_lens,0)!=FRAME_FAILED;
        }
    }
    if (!sensor_write(0x100,0)) ok=0;
    return ok;
}

int capture(Image *image) {
    base=rp1_base();
    if (!base) {
        print("CAM0: RP1 register window unavailable. ");
        return 0;
    }
    int dma=enable_dma();
    if (!dma) print("CAM0: RP1 PCIe DMA window unavailable. ");
    // I2C uses the same outbound path as UART and can test the connection
    // even when inbound DMA failed. Never start streaming without both.
    power_on();
    int id=sensor_read(0x16,2);
    if (id==0x708) {
        print("CAM0: IMX708 detected on I2C6. ");
    } else if (id<0) {
        print("CAM0: IMX708 ID read failed on I2C6. ");
    } else {
        print("CAM0: unexpected sensor ID="); print_uint(id); print(". ");
    }
    int ok=dma && id==0x708 && configure() && snapshot();
    RP(0xeb000)=1; // drop CAM0 power even after failure
    if (ok) convert(image);
    volatile uint8_t *bytes=(volatile uint8_t *)raw;
    for (size_t i=0;i<sizeof raw;i++) bytes[i]=0;
    bytes=embedded;
    for (size_t i=0;i<META_BYTES;i++) bytes[i]=0;
    return ok;
}
