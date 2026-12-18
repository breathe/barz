// A C entry point barz adds to libLiteRt: the Gated Delta Net custom operations.
//
// LiteRT ships these operations' kernels in its source
// (litert/experimental/custom_ops/gated_delta_net) but not in libLiteRt: an application
// links them and registers them on its compilation options, through a C++ function
// (`RegisterGatedDeltaNetCustomOps`) that takes LiteRT's C++ options object, as LiteRT-LM
// does. barz has the C options only, so this registers the same two kernels on those,
// through LiteRT's own C call. Compiled into libLiteRt from the same source, like
// barz_external_weights.cc.

#include "litert/barz/barz_custom_ops.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_options.h"
#include "litert/cc/litert_custom_op_kernel.h"
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_litert_custom_op.h"

extern "C" __attribute__((visibility("default"))) LiteRtStatus
LiteRtBarzAddGatedDeltaNetOps(LiteRtOptions options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // The kernels live as long as the library: options and the models compiled with them
  // keep pointers to them.
  static auto* const update =
      new litert::gated_delta_net::GatedDeltaUpdateCustomOpKernel();
  static auto* const tril_inv =
      new litert::gated_delta_net::TrilInvCustomOpKernel();
  for (litert::CustomOpKernel* kernel :
       {static_cast<litert::CustomOpKernel*>(update),
        static_cast<litert::CustomOpKernel*>(tril_inv)}) {
    LiteRtStatus status = LiteRtAddCustomOpKernelOption(
        options, kernel->OpName().c_str(), kernel->OpVersion(),
        &kernel->GetLiteRtCustomOpKernel(), kernel);
    if (status != kLiteRtStatusOk) {
      return status;
    }
  }
  return kLiteRtStatusOk;
}
