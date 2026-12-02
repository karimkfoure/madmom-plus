// Exercise the installed C interface with a bounded queue. The optional
// output file contains one text row per frame for the Python comparison.
#include "madmom_engine.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { samples = 44100 + 137, frames = (samples + 440) / 441, capacity = 10 };

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #expr, mm_engine_error()); \
    exit(EXIT_FAILURE); \
} } while (0)

static void drain(mm_engine *engine, mm_engine_frame_v1 *out, size_t *used) {
    int n = mm_engine_read(engine, out + *used, frames - *used);
    CHECK(n >= 0);
    *used += (size_t)n;
}

static void replay(mm_engine *engine, const float *pcm, size_t chunk,
                   mm_engine_frame_v1 *out) {
    size_t used = 0, full = 0;
    CHECK(mm_engine_reset(engine) == MM_ENGINE_OK);
    for (size_t offset = 0; offset < samples;) {
        size_t n = samples - offset, accepted = 0;
        if (n > chunk) n = chunk;
        int status = mm_engine_push(engine, pcm + offset, n, &accepted);
        if (status == MM_ENGINE_FULL) {
            CHECK(accepted == 0);
            size_t prior = used;
            drain(engine, out, &used);
            CHECK(used > prior);
            ++full;
            status = mm_engine_push(engine, pcm + offset, n, &accepted);
        }
        CHECK(status == MM_ENGINE_OK && accepted == n);
        offset += n;
    }
    drain(engine, out, &used);
    CHECK(full > 0 && used == frames);
    mm_engine_state_v1 state;
    CHECK(mm_engine_state(engine, &state) == MM_ENGINE_OK);
    CHECK(state.received_samples == samples && state.pending_frames == 0);
    CHECK(state.sample_index == (frames - 1) * 441);
}

static long peak_kib(void) {
#ifdef __linux__
    FILE *status = fopen("/proc/self/status", "r");
    CHECK(status);
    char line[256];
    long peak = -1;
    while (fgets(line, sizeof(line), status))
        if (sscanf(line, "VmHWM: %ld kB", &peak) == 1) break;
    CHECK(fclose(status) == 0 && peak > 0);
    return peak;
#else
    return 0;
#endif
}

int main(int argc, char **argv) {
    CHECK(argc == 2 || argc == 3);
    const mm_engine_config_v1 config = {
        sizeof(config), MM_ENGINE_ABI_V1, 8, 0, 1, capacity, {0, 0}};
    mm_engine *engine = mm_engine_create(argv[1], &config);
    CHECK(engine);
    static float pcm[samples];
    for (int i = 0; i < samples; ++i)
        pcm[i] = ((i * 37 % 251) - 125) * (i % 11025 < 600 ? 1.f/128 : 1.f/8192);
    const size_t chunks[] = {1, 147, 441, 4096};
    mm_engine_frame_v1 expected[frames], actual[frames];
    replay(engine, pcm, 441, expected);
    size_t events = 0;
    for (size_t j = 0; j < frames; ++j) events += expected[j].beat;
    CHECK(events > 0);
    for (size_t i = 0; i < sizeof(chunks) / sizeof(*chunks); ++i) {
        replay(engine, pcm, chunks[i], actual);
        for (size_t j = 0; j < frames; ++j) {
            CHECK(actual[j].sample_index == j * 441);
            CHECK(actual[j].beat == expected[j].beat);
            CHECK(memcmp(&actual[j].activation, &expected[j].activation, sizeof(float)) == 0);
        }
    }
    if (argc == 3) {
        FILE *file = fopen(argv[2], "w");
        CHECK(file);
        for (size_t j = 0; j < frames; ++j) {
            uint32_t bits;
            memcpy(&bits, &expected[j].activation, sizeof(bits));
            CHECK(fprintf(file, "%" PRIu64 " %" PRIu32 " %" PRIu32 "\n",
                          expected[j].sample_index, bits, expected[j].beat) > 0);
        }
        CHECK(fclose(file) == 0);
    }
    // Allow 1 MiB of process-level variation after all chunk sizes are warm.
    // Instrumented builds fault in sanitizer shadow pages over several replays.
    for (int i = 0; i < 16; ++i) replay(engine, pcm, 4096, actual);
    long warm_peak = peak_kib();
    for (int i = 0; i < 32; ++i) replay(engine, pcm, 4096, actual);
    const long final_peak = peak_kib();
    if (final_peak > warm_peak + 1024)
        fprintf(stderr, "Peak RSS grew from %ld to %ld KiB\n", warm_peak, final_peak);
    CHECK(final_peak <= warm_peak + 1024);
    mm_engine_destroy(engine);
    return 0;
}
