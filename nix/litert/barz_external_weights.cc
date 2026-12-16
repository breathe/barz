// One C entry point barz adds to libLiteRt: external weights read from a file, by group.
//
// LiteRT-LM bundles keep each TFLite model's large weights in separate sections of the
// bundle file, referenced from the model by named external buffer groups, so a weight that
// several models share (Gemma 4's token embedding table, read by the embedder and by the
// decoder's output projection) is stored once. LiteRT's weight loader mmaps those sections
// ("zero copy weight loading"). LiteRT exposes the option only in C++
// (`Options::SetExternalWeightScopedFile`, marked internal: it writes C++ objects into the
// runtime's options struct, so it holds only when the caller is built from the same source
// as the runtime). This file is compiled into libLiteRt itself, from the same source, and
// does what that method does, behind a C signature.
//
// The name carries `Barz` so it can never collide with a function LiteRT adds later; it
// starts with `LiteRt` because libLiteRt.so exports only `LiteRt*` symbols.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "litert/barz/barz_external_weights.h"
#include "litert/c/litert_common.h"
#include "litert/cc/internal/scoped_file.h"
#include "litert/cc/internal/scoped_weight_source.h"
#include "litert/core/options.h"

extern "C" __attribute__((visibility("default"))) LiteRtStatus
LiteRtBarzSetOptionsExternalWeights(LiteRtOptions options, const char* path,
                                    size_t num_groups,
                                    const char* const* group_names,
                                    const uint64_t* offsets,
                                    const uint64_t* lengths) {
  if (options == nullptr || path == nullptr || num_groups == 0 ||
      group_names == nullptr || offsets == nullptr || lengths == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  litert::ScopedWeightSource::SectionMap sections;
  sections.reserve(num_groups);
  for (size_t i = 0; i < num_groups; ++i) {
    if (group_names[i] == nullptr || lengths[i] == 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (!sections.emplace(group_names[i],
                          litert::ScopedWeightSection{offsets[i], lengths[i]})
             .second) {
      return kLiteRtStatusErrorInvalidArgument;  // a group named twice
    }
  }
  auto file = litert::ScopedFile::Open(path);
  if (!file.ok()) {
    return kLiteRtStatusErrorFileIO;
  }
  reinterpret_cast<LiteRtOptionsT*>(options)->scoped_weight_source =
      std::make_unique<litert::ScopedWeightSource>(std::move(*file),
                                                   std::move(sections));
  return kLiteRtStatusOk;
}
