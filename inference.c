// SPDX-License-Identifier: MIT
#include "vlm.h"
#include "sd.h"
#include <arm_acle.h>
#include <arm_neon.h>

typedef struct {
    unsigned pre, fn, gate, up, down, post, fp;
    unsigned q,k,v,qn,kn,o,ag,cin,conv,sliding;
} Layer;
#include "model.h"

_Static_assert(MODEL_SIZE <= 2UL<<30, "model exceeds mapping");
_Static_assert(CTX == ROPE_CONTEXT && GRID <= 32 && HEIGHT/16 <= 32, "regenerate RoPE");
// Keep the fixed physical mapping opaque to code using relocatable buffers.
static const uint8_t *model;
int verify_model(void) {
    model = MODEL;
#if !defined(VIRT) || defined(SD_TEST)
    if (!load_bundle((void *)MODEL, MODEL_SIZE)) return 0;
#endif
    print("Checking vlm.bin CRC...\n");
    uint32_t crc = ~0u;
    for (unsigned i = 0; i < MODEL_SIZE; i+=8)
        crc = __crc32d(crc, *(const uint64_t *)(model + i));
    if (~crc == MODEL_CRC) return 1;
    print("Model CRC mismatch. Expected "); print_uint(MODEL_CRC);
    print(", got "); print_uint(~crc); print(". Check the SD copy.\n");
    return 0;
}

static inline const float *weights(unsigned offset) {
    return (const float *)(model +  offset);
}

static inline float half(const uint8_t *p) { return *(const __fp16 *)p; }
// GGML Q6_K stores 128 low-nibble bytes, 64 high-bit bytes,
// sixteen signed scales and a half-precision multiplier.
static inline int8x16_t unpack6(const uint8_t *p, int j, int k) {
    uint8x16_t lo = vld1q_u8(p + (j/4)*64 + (j&1)*32 + k);
    uint8x16_t hi = vld1q_u8(p + 128 + (j/4)*32 + k);
    lo = j & 2 ? vshrq_n_u8(lo, 4) : vandq_u8(lo, vdupq_n_u8(15));
    hi = vshlq_u8(hi, vdupq_n_s8(-2*(j&3)));
    hi = vshlq_n_u8(vandq_u8(hi, vdupq_n_u8(3)), 4);
    return vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, hi)), vdupq_n_s8(32));
}

typedef struct { int8_t q[FF]; float scale[FF/32]; } Activation;
static inline float dot6(const uint8_t *p, const Activation *a, int n) {
    float total = 0;
    for (int i = 0; i < n; i += 256, p += 210) {
        const int8_t *s = (const int8_t *)(p + 192);
        float sum = 0;
        for (int j = 0; j < 8; j++) {
            int b = i/32 + j, pair = 0;
            for (int k = 0; k < 32; k += 16) {
                int32x4_t dot = vdotq_s32(vdupq_n_s32(0), unpack6(p,j,k),
                                          vld1q_s8(a->q + b*32 + k));
                pair += s[j*2+k/16] * vaddvq_s32(dot);
            }
            sum += a->scale[b] * pair;
        }
        total += half(p+208) * sum;
    }
    return total;
}

static void embed(float *x, unsigned id) {
    const uint8_t *p = model +  TOKEN_EMBD_WEIGHT + id * (DIM/256*210);
    for (int i = 0; i < DIM; i += 256, p += 210) {
        const int8_t *s = (const int8_t *)(p+192);
        for (int j = 0; j < 16; j++) {
            int8_t v[16];
            vst1q_s8(v, unpack6(p, j/2, (j&1)*16));
            for (int k = 0; k < 16; k++)
                x[i+16*j+k] = v[k] * s[j] * half(p+208);
        }
    }
}

static float exp_fast(float x) {
    if (x < -80) return 0;
    if (x > 80) x = 80;
    int n = (int)__builtin_nearbyintf(x * 1.44269504f);
    float r = x - n * 0.69314718f;
    union { uint32_t bits; float f; } factor = { (unsigned)(n+127) << 23 };
    return factor.f * (1+r*(1+r*(0.5f+r*(1/6.f+r*(1/24.f+r/120.f)))));
}

// The same workspace serves a raster of visual patches, prompt chunks and decode.
enum { BATCH=PATCHES, TILE=8 };
static Activation act[BATCH];
static float state[BATCH*DIM], tmp[BATCH*DIM], out[BATCH*DIM];
static float a[BATCH*FF], b[BATCH*FF], scores[CORES][CTX];
static float q[BATCH*DIM], gate[BATCH*16], k[BATCH*KV], v[BATCH*KV];
static float image_tokens[MAX_IMAGES][VIS*DIM], logits[END+1];
static float keys[11][CTX*KV], values[11][CTX*KV], history[24][7][DIM];
static int cursor;

size_t memory_bytes(void) {
    extern const uint8_t _start[], __kernel_end[];
    size_t kernel=(uintptr_t)__kernel_end-(uintptr_t)_start;
    // Both KV arrays are in .bss. Exclude the unused rows of this conversation.
    size_t per_token=(sizeof keys+sizeof values)/CTX;
    return kernel + MODEL_SIZE - (CTX-cursor)*per_token;
}
extern const struct {
    float text[2][CTX][64][2];
    float axis[32][16][2];
} rope;

typedef struct { const float *x; int n, cols; } Input;
static void quantize(unsigned core, void *arg) {
    Input *p = arg;
    for (int t=core; t<p->n; t+=CORES) {
        const float *x = p->x+t*p->cols;
        for (int i=0; i<p->cols; i+=32) {
            float max=0;
            for (int j=0;j<32;j++) max=__builtin_fmaxf(max,__builtin_fabsf(x[i+j]));
            act[t].scale[i/32]=max/127;
            float inv=max ? 127/max : 0;
            for (int j=0; j<32; j++)
                act[t].q[i+j]=(int)__builtin_nearbyintf(x[i+j]*inv);
        }
    }
}

// Q4_0 stores low and high nibbles 16 columns apart. Reuse each
// unpacked weight block for up to eight tokens before advancing.
typedef struct { unsigned offset; float *y; int n, rows, cols, q8; } Product;
static void product(unsigned core, void *arg) {
    Product *p=arg;
    int stride=p->q8 ? 34 : 18, rows=p->rows, blocks=p->cols/32;
    for (int r=rows*core/CORES; r<rows*(int)(core+1)/CORES; r++) {
        for (int t=0; t<p->n; t+=TILE) {
            int nt=p->n-t < TILE ? p->n-t : TILE;
            float acc[TILE]={0};
            const uint8_t *w=model + p->offset+r*blocks*stride;
            for (int j=0; j<blocks; j++, w+=stride) {
                int8x16_t lo,hi;
                if (p->q8) {
                    lo=vld1q_s8((const int8_t *)w+2);
                    hi=vld1q_s8((const int8_t *)w+18);
                } else {
                    uint8x16_t raw=vld1q_u8(w+2);
                    lo=vreinterpretq_s8_u8(vsubq_u8(vandq_u8(raw,vdupq_n_u8(15)),vdupq_n_u8(8)));
                    hi=vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(raw,4),vdupq_n_u8(8)));
                }
                float d=half(w);
                for (int u=0; u<nt; u++) {
                    const Activation *z=&act[t+u];
                    const int8_t *x=z->q+j*32;
                    int32x4_t dot=vdotq_s32(vdupq_n_s32(0),lo,vld1q_s8(x));
                    dot=vdotq_s32(dot,hi,vld1q_s8(x+16));
                    acc[u]+=d*z->scale[j]*vaddvq_s32(dot);
                }
            }
            for (int u=0; u<nt; u++) p->y[(t+u)*rows+r]=acc[u];
        }
    }
}

static void prepare(const float *x,int n,int cols) {
    parallel(quantize,&(Input){x,n,cols});
}
static void mm(unsigned offset,float *y,int n,int rows,int cols,int q8) {
    parallel(product,&(Product){offset,y,n,rows,cols,q8});
}

static __attribute__((noinline)) void rms(float *dst,const float *x,int d,unsigned offset) {
    float ss=0;
    for (int i=0;i<d;i++) ss+=x[i]*x[i];
    float scale=1/__builtin_sqrtf(ss/d+1e-5f);
    const float *w=weights(offset);
    for (int i=0;i<d;i++) dst[i]=scale*x[i]*w[i];
}

static void normalize(int n,int d,unsigned offset) {
    for (int i=0;i<n;i++) rms(tmp+i*d,state+i*d,d,offset);
}

static void residual(int n,int d,unsigned post) {
    if (post) for (int i=0;i<n;i++) rms(out+i*d,out+i*d,d,post);
    for (int i=0;i<n*d;i++) state[i]+=out[i];
}

static void rotate(float *x,int head,int pos,int vision,int sliding) {
    int pairs=vision ? 32 : sliding ? 64 : 32;
    for (int i=0;i<pairs;i++) {
        const float *cs=vision ? rope.axis[i<16 ? pos/GRID : pos%GRID][i%16]
                               : rope.text[sliding][pos][i];
        float lo=x[i], hi=x[i+head/2];
        x[i]=lo*cs[0]-hi*cs[1];
        x[i+head/2]=hi*cs[0]+lo*cs[1];
    }
}

typedef struct { int n, pos, visual; const Layer *l; float *key,*value; } Attention;
static void attend(unsigned core,void *arg) {
    Attention *p=arg;
    int head=p->visual ? 64 : 128;
    float *s=scores[core];
    for (int i=core; i<p->n*16; i+=CORES) {
        int t=i/16, h=i%16, off=(h/(p->visual ? 2 : 4))*head;
        int end=p->visual ? p->n : p->pos+t+1;
        int start=p->l->sliding && end>256 ? end-256 : 0;
        float *query=q+i*head, *result=tmp+i*head;
        float max=-1e30f;
        for (int j=start;j<end;j++) {
            const float *key=p->key+j*KV+off;
            float sum=0;
            for (int z=0;z<head;z++) sum+=query[z]*key[z];
            s[j]=sum*(p->visual ? 0.125f : 0.088388347648f);
            if (s[j]>max) max=s[j];
        }
        float total=0;
        for (int z=0;z<head;z++) result[z]=0;
        for (int j=start;j<end;j++) {
            const float *value=p->value+j*KV+off;
            float alpha=exp_fast(s[j]-max);
            total+=alpha;
            for (int z=0;z<head;z++) result[z]+=value[z]*alpha;
        }
        float scale=1/total;
        if (!p->visual) scale/=1+exp_fast(-gate[i]);
        for (int z=0;z<head;z++) result[z]*=scale;
    }
}

static void attention(const Layer *l,int n,int pos,int vis,int layer) {
    int d=vis ? VD : DIM, head=d/16;
    float *key=vis ? k : keys[layer/2-1], *value=vis ? v : values[layer/2-1];
    mm(l->q,q,n,d,d,vis);
    mm(l->k,key+pos*KV,n,KV,d,vis);
    mm(l->v,value+pos*KV,n,KV,d,vis);
    if (!vis) mm(l->ag,gate,n,16,d,0);
    for (int t=0;t<n;t++) {
        for (int i=0;i<d;i+=head) {
            float *x=q+t*d+i;
            rms(x,x,head,l->qn);
            rotate(x,head,t+pos,vis,l->sliding);
        }
        for (int i=0;i<KV;i+=head) {
            float *x=key+(pos+t)*KV+i;
            rms(x,x,head,l->kn);
            rotate(x,head,t+pos,vis,l->sliding);
        }
    }
    parallel(attend,&(Attention){n,pos,vis,l,key,value});
}

// Depthwise spatial window for vision, causal seven-tap ring for text.
// After a context reset, u<=at excludes stale ring entries until overwritten.
static void convolution(const Layer *l,int n,int pos,int vis,int layer) {
    int d=vis ? VD : DIM;
    mm(l->cin,a,n,3*d,d,vis);
    const float *filter=weights(l->conv);
    for (int t=0;t<n;t++) {
        float *x=a+t*3*d;
        for (int j=0;j<d;j++) x[j]*=x[2*d+j];
    }
    for (int t=0;t<n;t++) {
        float *x=a+t*3*d;
        if (vis) {
            float *y=tmp+t*d;
            for (int j=0;j<d;j++) y[j]=0;
            for (int dy=-1;dy<=1;dy++) for (int dx=-1;dx<=1;dx++) {
                int row=t/GRID+dy, col=t%GRID+dx;
                if (row<0 || row>=HEIGHT/16 || col<0 || col>=GRID) continue;
                const float *src=a+(row*GRID+col)*3*d;
                for (int j=0;j<d;j++) y[j]+=src[j]*filter[j*9+(dy+1)*3+dx+1];
            }
            for (int j=0;j<d;j++) y[j]*=x[d+j];
        } else {
            int at=pos+t;
            for (int j=0;j<d;j++) history[layer][at%7][j]=x[j];
            for (int j=0;j<d;j++) {
                float sum=0;
                for (int u=0;u<7 && u<=at;u++)
                    sum+=history[layer][(at-u)%7][j]*filter[j*7+6-u];
                tmp[t*d+j]=sum*x[d+j];
            }
        }
    }
}

static void layers(int n,int pos,int vis) {
    int d=vis ? VD : DIM, ff=vis ? VF : FF;
    for (int i=0;i<(vis ? 14 : 24);i++) {
        const Layer *l=vis ? &visual[i] : &language[i];
        normalize(n,d,l->pre);
        prepare(tmp,n,d);
        if (l->cin) convolution(l,n,pos,vis,i);
        else attention(l,n,pos,vis,i);
        prepare(tmp,n,d);
        mm(l->o,out,n,d,d,vis);
        residual(n,d,l->post);
        normalize(n,d,l->fn);
        prepare(tmp,n,d);
        mm(l->gate,a,n,ff,d,vis);
        mm(l->up,b,n,ff,d,vis);
        for (int j=0;j<n*ff;j++) a[j]=a[j]*b[j]/(1+exp_fast(-a[j]));
        prepare(a,n,ff);
        mm(l->down,out,n,d,ff,vis);
        residual(n,d,l->fp);
    }
}

static void patchify(unsigned core,void *arg) {
    const Image *im=arg;
    const __fp16 *w0=(const __fp16 *)(model + V_PATCH_EMBD_WEIGHT);
    const __fp16 *w1=(const __fp16 *)(model + V_PATCH_EMBD_WEIGHT_1);
    for (int t=core;t<PATCHES;t+=CORES) {
        float patch[768];
        for (int c=0;c<3;c++) for (int y=0;y<16;y++) for (int x=0;x<16;x++)
            patch[c*256+y*16+x]=im->rgb[t/GRID*16+y][t%GRID*16+x][c]/127.5f-1;
        for (int i=0;i<VD;i++) {
            float sum=0;
            for (int j=0;j<768;j++)
                sum+=patch[j]*((float)w0[i*768+j]+(float)w1[i*768+j]);
            state[t*VD+i]=sum;
        }
        rms(state+t*VD,state+t*VD,VD,V_EMBEDDING_NORM_WEIGHT);
    }
}

void vision(const Image *image,unsigned slot) {
    parallel(patchify,(void *)image);
    layers(PATCHES,0,1);
    // LayerNorm each patch, then gather 2x2 neighborhoods in raster order.
    for (int t=0;t<PATCHES;t++) {
        float *x=state+t*VD, mean=0,ss=0;
        for (int i=0;i<VD;i++) mean+=x[i];
        mean/=VD;
        for (int i=0;i<VD;i++) { x[i]-=mean; ss+=x[i]*x[i]; }
        float scale=1/__builtin_sqrtf(ss/VD+1e-6f);
        int y=t/GRID, col=t%GRID;
        int dest=(y/2*(GRID/2)+col/2)*4+(y%2)*2+col%2;
        for (int i=0;i<VD;i++)
            tmp[dest*VD+i]=x[i]*scale*weights(MM_INPUT_NORM_WEIGHT)[i]+weights(MM_INPUT_NORM_BIAS)[i];
    }
    prepare(tmp,VIS,4096);
    mm(MM_0_WEIGHT,a,VIS,4096,4096,1);
    for (int j=0;j<VIS*4096;j++) {
        float x=a[j]+weights(MM_0_BIAS)[j%4096];
        // tanh approximation to GELU expressed as a sigmoid.
        a[j]=x/(1+exp_fast(-1.59576912f*x*(1+0.044715f*x*x)));
    }
    prepare(a,VIS,4096);
    mm(MM_2_WEIGHT,image_tokens[slot],VIS,DIM,4096,1);
    for (int j=0;j<VIS*DIM;j++) image_tokens[slot][j]+=weights(MM_2_BIAS)[j%DIM];
}

static void classify(unsigned core,void *unused) {
    (void)unused;
    for (int i=(END+1)*core/CORES; i<(END+1)*(int)(core+1)/CORES; i++) {
        const uint8_t *w=model + TOKEN_EMBD_WEIGHT+i*(DIM/256*210);
        logits[i]=dot6(w,act,DIM);
    }
}
static unsigned predict(int n) {
    rms(tmp,state+(n-1)*DIM,DIM,OUTPUT_NORM_WEIGHT);
    prepare(tmp,1,DIM);
    parallel(classify,NULL);
    unsigned best=0;
    for (unsigned i=1;i<=END;i++) if ((i<NORMAL || i==END || i==EOT) && logits[i]>logits[best]) best=i;
    return best;
}

int context_used(void) { return cursor; }

void reset_context(void) {
    // Text attention and the convolution ring both use the absolute position.
    // At position zero neither can read entries from the previous conversation.
    cursor=0;
}

// Keep the two-token suffix on the same relocatable path as other batches.
// GCC's fixed-size specialization can embed absolute buffer addresses.
static __attribute__((noipa)) int append_tokens(const unsigned *ids,int n) {
    int done=0, count=0;
    while (done<n) {
        count=n-done < BATCH ? n-done : BATCH;
        for (int i=0;i<count;i++) {
            unsigned id=ids[done+i];
            if (id<IMAGE_BASE) embed(state+i*DIM,id);
            else {
                int j=id-IMAGE_BASE;
                const float *src=image_tokens[j/VIS]+(j%VIS)*DIM;
                for (int z=0;z<DIM;z++) state[i*DIM+z]=src[z];
            }
        }
        layers(count,cursor,0);
        cursor+=count;
        done+=count;
    }
    return count;
}

void finish_turn(void) {
    // Close the assistant turn even after a length-limited reply.
    const unsigned suffix[]={END,207};
    append_tokens(suffix,2);
}

unsigned prefill(const unsigned *ids,int n) {
    return predict(append_tokens(ids,n));
}

unsigned generate(unsigned token) {
    embed(state,token);
    layers(1,cursor++,0);
    return predict(1);
}
