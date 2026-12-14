// SPDX-License-Identifier: MIT
// Read only FAT32 metadata, root directories and VLM.BIN. No FAT writes.
#include "vlm.h"
#include "sd.h"

typedef struct {
    uint32_t fat, data, root, last, spc;
    uint32_t cached;
    _Alignas(4) uint8_t table[512];
} Volume;
static _Alignas(4) uint8_t buf[512];

static uint16_t le16(const uint8_t *p) { return p[0] | p[1]<<8; }
static uint32_t le32(const uint8_t *p) { return le16(p) | (uint32_t)le16(p+2)<<16; }
static int valid(const Volume *v,uint32_t c) { return c>=2 && c<=v->last; }

static int mount(Volume *v,uint32_t first,uint32_t span) {
    if (!sd_read(first,1,buf) || le16(buf+510)!=0xaa55 ||
        le16(buf+11)!=512 || le16(buf+17) || le16(buf+22)) return 0;
    unsigned spc=buf[13], copies=buf[16], reserved=le16(buf+14);
    uint32_t total=le32(buf+32), fatlen=le32(buf+36);
    uint64_t offset=reserved+(uint64_t)copies*fatlen;
    if (!spc || spc>128 || (spc&(spc-1)) || !reserved || !copies ||
        total>span || offset>=total || first>UINT32_MAX-(total-1)) return 0;
    unsigned active=(buf[40]&128) ? buf[40]&15 : 0;
    if (active>=copies) return 0;
    v->fat=first+reserved+active*fatlen;
    v->data=first+offset;
    v->spc=spc;
    v->last=1+(total-offset)/spc;
    v->root=le32(buf+44);
    v->cached=UINT32_MAX;
    return v->last<0x0ffffff0 && v->last<(uint64_t)fatlen*128 && valid(v,v->root);
}

static uint32_t next(Volume *v,uint32_t c) {
    uint32_t block=v->fat+c/128;
    if (block!=v->cached) {
        if (!sd_read(block,1,v->table)) return 0;
        v->cached=block;
    }
    return le32(v->table+4*(c%128))&0x0fffffff;
}

static uint32_t sector(const Volume *v,uint32_t c) {
    return v->data+(c-2)*v->spc;
}

static int find_file(Volume *v,uint32_t *file,uint32_t *size) {
    uint32_t c=v->root;
    // Bound directory traversal even on a cyclic FAT chain.
    for (unsigned left=4096; valid(v,c) && left; c=next(v,c)) {
        for (unsigned i=0;i<v->spc && left;i++,left--) {
            if (!sd_read(sector(v,c)+i,1,buf)) return 0;
            for (int j=0;j<512;j+=32) {
                const uint8_t *e=buf+j;
                if (!e[0]) return 0;
                if (e[0]==0xe5 || (e[11]&0x18)) continue;
                int k=0;
                while (k<11 && e[k]=="VLM     BIN"[k]) k++;
                if (k!=11) continue;
                *size=le32(e+28);
                *file=(uint32_t)le16(e+20)<<16 | le16(e+26);
                return 1;
            }
        }
    }
    return 0;
}

static int read_file(Volume *v,uint32_t c,uint32_t size,uint8_t *dest) {
    uint32_t left=size;
    const unsigned step=64u<<20;
    unsigned progress=step;
    while (left) {
        if (!valid(v,c)) return 0;
        unsigned count=v->spc;
        uint32_t following=next(v,c);
        // Coalesce consecutive clusters into reads of up to 128 KiB.
        while (count+v->spc<=256 && count*512<left && valid(v,following) &&
               following==c+count/v->spc) {
            count+=v->spc;
            following=next(v,following);
        }
        unsigned bytes=count*512 < left ? count*512 : left;
        unsigned whole=bytes/512;
        if (whole && !sd_read(sector(v,c),whole,dest)) return 0;
        if (bytes%512) {
            if (!sd_read(sector(v,c)+whole,1,buf)) return 0;
            for (unsigned j=0;j<bytes%512;j++) dest[whole*512+j]=buf[j];
        }
        dest+=bytes;
        left-=bytes;
        if (size-left>=progress) {
            print_uint((size-left)>>20); print(" MiB\n");
            progress+=step;
        }
        c=following;
    }
    return c>=0x0ffffff8;
}

int load_bundle(void *dst,uint32_t expected) {
    Volume v;
    uint32_t start[4]={0}, span[4]={0}, size=0, file=0;
    print("SD: opening /vlm.bin\n");
    if (!sd_init() || !sd_read(0,1,buf)) return 0;
    for (int i=0;i<4;i++) {
        start[i]=le32(buf+454+16*i);
        span[i]=le32(buf+458+16*i);
    }
    // Accept either a bare FAT32 volume or a FAT32 primary MBR partition.
    int mounted=mount(&v,0,UINT32_MAX), found=0;
    if (mounted) found=find_file(&v,&file,&size);
    else for (int i=0;i<4;i++) {
        if (!start[i] || !span[i] || !mount(&v,start[i],span[i])) continue;
        mounted=1;
        if (!find_file(&v,&file,&size)) continue;
        found=1;
        // A failed copy on a small boot partition may leave a truncated file.
        if (size==expected) {
            print("SD: MBR partition "); print_uint(i+1); print("\n");
            break;
        }
    }
    if (!mounted) { print("SD: no FAT32 volume. Use MBR and 512-byte sectors.\n"); return 0; }
    if (!found) { print("SD: vlm.bin missing from FAT32 root.\n"); return 0; }
    print("SD: vlm.bin bytes="); print_uint(size); print("\n");
    if (size!=expected) {
        print("SD: expected bytes="); print_uint(expected); print(". Copy vlm.bin again.\n");
        return 0;
    }
    if (!read_file(&v,file,size,dst)) {
        print("SD: incomplete read or invalid FAT chain.\n");
        return 0;
    }
    return 1;
}
