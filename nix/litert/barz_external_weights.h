// barz's one C entry point in libLiteRt (barz_external_weights.cc).
#ifndef BARZ_EXTERNAL_WEIGHTS_H_
#define BARZ_EXTERNAL_WEIGHTS_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Makes the model compiled with `options` read its external weights from `path`: each named
// external buffer group is the `lengths[i]` bytes at `offsets[i]` of that file, which
// LiteRT's weight loader maps. The file is opened here and owned by `options` until a
// compiled model is created with them, which takes it over (so `options` serve one
// compilation). The file must not change while mapped.
LiteRtStatus LiteRtBarzSetOptionsExternalWeights(LiteRtOptions options, const char* path,
                                                 size_t num_groups,
                                                 const char* const* group_names,
                                                 const uint64_t* offsets,
                                                 const uint64_t* lengths);

#ifdef __cplusplus
}
#endif

#endif  // BARZ_EXTERNAL_WEIGHTS_H_
