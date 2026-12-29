/*
 * C ABI contract verification test compiled against include/melstride.h and
 * linked directly against libmelstride_ffi.
 *
 * Without arguments, exercises ABI version, NULL no-op freeing/closing,
 * argument validation, invalid UTF-8 rejection, and unknown-model errors.
 *
 * With `<model> <wav1> [wav2 ...]`, also exercises full open -> transcribe
 * (reusing the same session across clips) -> close.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "melstride.h"

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            return EXIT_FAILURE;                                             \
        }                                                                    \
    } while (0)

int main(int argc, char **argv) {
    /* 1. ABI version */
    CHECK(melstride_abi_version() == 1u);
    CHECK(melstride_abi_version() == MELSTRIDE_ABI_VERSION);

    /* 2. NULL close and free are safe no-ops */
    melstride_close(NULL);
    melstride_string_free(NULL);

    /* 3. melstride_open argument validation */
    {
        char *err = NULL;
        int32_t rc = melstride_open("whisper:tiny", NULL, &err);
        CHECK(rc == MELSTRIDE_ERR_INVALID_ARGUMENT);
        CHECK(err != NULL && strlen(err) > 0);
        melstride_string_free(err);

        rc = melstride_open("whisper:tiny", NULL, NULL);
        CHECK(rc == MELSTRIDE_ERR_INVALID_ARGUMENT);
    }
    {
        MelstrideSession *session = (MelstrideSession *)(uintptr_t)0x1;
        char *err = NULL;
        int32_t rc = melstride_open(NULL, &session, &err);
        CHECK(rc == MELSTRIDE_ERR_INVALID_ARGUMENT);
        CHECK(session == NULL);
        CHECK(err != NULL && strlen(err) > 0);
        melstride_string_free(err);
    }
    {
        const unsigned char bad_utf8[3] = {0xffu, 0xfeu, 0x00u};
        MelstrideSession *session = (MelstrideSession *)(uintptr_t)0x1;
        char *err = NULL;
        int32_t rc = melstride_open((const char *)bad_utf8, &session, &err);
        CHECK(rc == MELSTRIDE_ERR_INVALID_ARGUMENT);
        CHECK(session == NULL);
        CHECK(err != NULL && strstr(err, "UTF-8") != NULL);
        melstride_string_free(err);
    }
    {
        MelstrideSession *session = (MelstrideSession *)(uintptr_t)0x1;
        char *err = NULL;
        int32_t rc = melstride_open("missing:unknown", &session, &err);
        CHECK(rc == MELSTRIDE_ERR_MODEL);
        CHECK(session == NULL);
        CHECK(err != NULL && strlen(err) > 0);
        melstride_string_free(err);
    }

    /* 4. melstride_transcribe_wav argument validation */
    {
        char *err = NULL;
        int32_t rc = melstride_transcribe_wav(NULL, "speech.wav", NULL, &err);
        CHECK(rc == MELSTRIDE_ERR_INVALID_ARGUMENT);
        CHECK(err != NULL && strlen(err) > 0);
        melstride_string_free(err);
    }
    {
        char *text = (char *)(uintptr_t)0x1;
        char *err = NULL;
        int32_t rc = melstride_transcribe_wav(NULL, "speech.wav", &text, &err);
        CHECK(rc == MELSTRIDE_ERR_INVALID_ARGUMENT);
        CHECK(text == NULL);
        CHECK(err != NULL && strlen(err) > 0);
        melstride_string_free(err);
    }

    /* 5. Optional end-to-end session test when given <model> <wav...> */
    if (argc >= 3) {
        MelstrideSession *session = NULL;
        char *err = NULL;
        int32_t rc = melstride_open(argv[1], &session, &err);
        if (rc != MELSTRIDE_OK) {
            fprintf(
                stderr,
                "FAIL open(%s): rc=%d err=%s\n",
                argv[1],
                (int)rc,
                err ? err : "(null)"
            );
            melstride_string_free(err);
            return EXIT_FAILURE;
        }
        CHECK(session != NULL);
        CHECK(err == NULL);

        for (int i = 2; i < argc; ++i) {
            char *text = NULL;
            err = NULL;
            rc = melstride_transcribe_wav(session, argv[i], &text, &err);
            if (rc != MELSTRIDE_OK) {
                fprintf(
                    stderr,
                    "FAIL transcribe(%s): rc=%d err=%s\n",
                    argv[i],
                    (int)rc,
                    err ? err : "(null)"
                );
                melstride_string_free(err);
                melstride_close(session);
                return EXIT_FAILURE;
            }
            CHECK(text != NULL);
            CHECK(err == NULL);
            CHECK(strlen(text) > 0);
            melstride_string_free(text);
        }

        melstride_close(session);
    }

    return EXIT_SUCCESS;
}
