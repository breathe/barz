// barz's second C entry point in libLiteRt (barz_custom_ops.cc).
#ifndef BARZ_CUSTOM_OPS_H_
#define BARZ_CUSTOM_OPS_H_

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Makes the model compiled with `options` find the Gated Delta Net operations
// (`gated_delta_update`, `gdn_tril_inv`), which a model with layers of that kind names as
// custom operations (Qwen4's 30 layers of a fixed-size state are). On the CPU.
LiteRtStatus LiteRtBarzAddGatedDeltaNetOps(LiteRtOptions options);

#ifdef __cplusplus
}
#endif

#endif  // BARZ_CUSTOM_OPS_H_
