// SPDX-License-Identifier: MIT
// Drive the actual chat loop and tokenizer with a simulated model at the
// context boundary. The full model test covers multi-turn inference.
#include "vlm.h"

__asm__(".pushsection .rodata\n.balign 64\n.global tokenizer\ntokenizer:\n"
        ".incbin \"build/tokenizer.bin\"\n.popsection\n");

static void finish(int result) {
    register long x0 __asm__("x0")=result;
    register long x8 __asm__("x8")=93;
    __asm__ volatile("svc #0" :: "r"(x0), "r"(x8));
    __builtin_unreachable();
}
#define CHECK(expr) do { if (!(expr)) finish(__LINE__); } while (0)

static int used, resets, turns, encoded, captures;
static const char input[]="/capture\nx\n/capture\n\xff\nx\n/capture\n/reset\nx\n";

int poll_byte(void) {
    static unsigned i;
    if (input[i]) return (unsigned char)input[i++];
    CHECK(turns==3 && resets==2 && captures==3 && encoded==2);
    finish(0);
    return -1;
}
void write_byte(unsigned char c) { (void)c; }
void print(const char *s) { (void)s; }
uint64_t ticks(void) { return 0; }
uint64_t timer_hz(void) { return 1; }
size_t memory_bytes(void) { return 0; }
int context_used(void) { return used; }

void reset_context(void) {
    if (!resets) CHECK(used==CTX && turns==1);
    else CHECK(turns==2 && captures==3);
    used=0;
    resets++;
}
int capture(Image *image) { image->rgb[0][0][0]=++captures; return 1; }
void vision(const Image *image, unsigned slot) {
    CHECK(slot==0 && image->rgb[0][0][0]==encoded+1);
    CHECK(resets==encoded);
    encoded++;
}
unsigned prefill(const unsigned *ids,int n) {
    CHECK(turns==resets);
    CHECK((ids[0]==BOS)==(used==0));
    CHECK(n==11+(used==0)+(turns<2 ? VIS+2 : 0));
    CHECK(used+n+REPLY+2<=CTX);
    used+=n;
    return turns ? END : 0;
}
unsigned generate(unsigned token) {
    CHECK(token==0 && !turns);
    used++;
    return 0;
}
void finish_turn(void) {
    used+=2;
    if (!turns) CHECK(used==CTX);
    turns++;
}
void _start(void) {
    // Existing history leaves exactly enough room for a photo, one text
    // token, the template without BOS, a maximum reply and its delimiter.
    used=CTX-(VIS+2+11+REPLY+2);
    chat();
    finish(1);
}
