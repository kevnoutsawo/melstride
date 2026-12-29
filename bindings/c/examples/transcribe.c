/*
 * Minimal Melstride C example: open one local transcription session and
 * transcribe one or more WAV files while reusing the loaded model.
 *
 * Build (from bindings/c after `cargo build --release`):
 *   cc -std=c99 -Wall -Wextra -Wpedantic -Iinclude examples/transcribe.c \
 *      -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lmelstride_ffi -o transcribe
 *
 * Run:
 *   ./transcribe whisper:tiny speech.wav [more.wav ...]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "melstride.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model> <wav-file> [wav-file ...]\n", argv[0]);
        return EXIT_FAILURE;
    }

    uint32_t abi = melstride_abi_version();
    if (abi != MELSTRIDE_ABI_VERSION) {
        fprintf(
            stderr,
            "melstride ABI mismatch: header=%u library=%u\n",
            (unsigned)MELSTRIDE_ABI_VERSION,
            (unsigned)abi
        );
        return EXIT_FAILURE;
    }

    const char *model = argv[1];
    MelstrideSession *session = NULL;
    char *error = NULL;

    int32_t rc = melstride_open(model, &session, &error);
    if (rc != MELSTRIDE_OK) {
        fprintf(
            stderr,
            "melstride_open(%s) failed (code=%d): %s\n",
            model,
            (int)rc,
            error != NULL ? error : "(no error message)"
        );
        melstride_string_free(error);
        return EXIT_FAILURE;
    }

    int exit_code = EXIT_SUCCESS;
    for (int i = 2; i < argc; ++i) {
        const char *wav_path = argv[i];
        char *text = NULL;
        error = NULL;

        rc = melstride_transcribe_wav(session, wav_path, &text, &error);
        if (rc != MELSTRIDE_OK) {
            fprintf(
                stderr,
                "melstride_transcribe_wav(%s) failed (code=%d): %s\n",
                wav_path,
                (int)rc,
                error != NULL ? error : "(no error message)"
            );
            melstride_string_free(error);
            exit_code = EXIT_FAILURE;
            break;
        }

        if (argc > 3) {
            printf("%s: %s\n", wav_path, text);
        } else {
            printf("%s\n", text);
        }
        melstride_string_free(text);
    }

    melstride_close(session);
    return exit_code;
}
