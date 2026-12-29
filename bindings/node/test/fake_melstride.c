/* Test double implementing the melstride C ABI v1. Not shipped. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>

typedef struct { int open; } MelstrideSession;

uint32_t melstride_abi_version(void) { return 1; }

int32_t melstride_open(const char *model, MelstrideSession **out, char **error) {
  *out = NULL; *error = NULL;
  if (strcmp(model, "bad") == 0) { *error = strdup("bad model"); return 2; }
  *out = calloc(1, sizeof **out);
  (*out)->open = 1;
  return 0;
}

int32_t melstride_transcribe_wav(MelstrideSession *s, const char *path, char **text, char **error) {
  *text = NULL; *error = NULL;
  if (!s || !s->open) { *error = strdup("closed"); return 1; }
  if (strstr(path, "missing")) { *error = strdup("no such file"); return 3; }
  if (strstr(path, "slow")) usleep(300 * 1000);
  char buf[512];
  snprintf(buf, sizeof buf, "héllo from %s", path); /* non-ASCII: UTF-8 check */
  *text = strdup(buf);
  return 0;
}

void melstride_close(MelstrideSession *s) { free(s); }
void melstride_string_free(char *s) { free(s); }
