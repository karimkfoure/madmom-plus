#include <madmom_engine.h>

int main(void) {
    if (mm_engine_version() != MM_ENGINE_ABI_V1)
        return 1;
    if (mm_engine_create(NULL, NULL) != NULL)
        return 2;
    return mm_engine_error()[0] == '\0';
}
