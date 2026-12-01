// Card-free: pick_image() on a real nvcc 13.3 fatbin whose sm_120 entry is a zstd frame flagged 0x8000 (Mia v3.5's
// nvfp4_experts.fatbin), and on an uncompressed one. White-box: includes tfcuda.c (TFCUDA_SRC) so an older tfcuda
// can be built as the control, which must fail the first case.
#include "tinynv.h"
#include "cubin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef TFCUDA_SRC
#define TFCUDA_SRC "../tfcuda.c"
#endif
#include TFCUDA_SRC
static unsigned char *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
  fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
  unsigned char *b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(2); fclose(f); return b;
}
static int one(const char *path, int expect_ok) {
  size_t n; unsigned char *b = slurp(path, &n);
  const unsigned char *elf; size_t len; void *owned = NULL;
  CUresult r = pick_image(b, &elf, &len, &owned);
  int ok = r == CU_OK && len > 4 && !memcmp(elf, "\x7f" "ELF", 4);
  if (ok) { tinynv_cubin_t c; memset(&c, 0, sizeof c); ok = !tinynv_cubin_parse(elf, len, &c); }
  printf("%s %s: pick_image %d, elf %zu bytes, parse %s\n", ok == expect_ok ? "PASS" : "FAIL", path, (int)r, ok ? len : 0, ok ? "ok" : "no");
  free(owned); free(b); return ok == expect_ok ? 0 : 1;
}
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s ZSTD_FATBIN PLAIN_FATBIN\n", argv[0]); return 2; }
  g_props.cc_major = 12; g_props.cc_minor = 0;
  return one(argv[1], 1) | one(argv[2], 1);
}
