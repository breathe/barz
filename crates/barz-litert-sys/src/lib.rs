//! Raw declarations of the LiteRT C API functions barz calls.
//!
//! Hand-written, not generated: the set is small (about 44 functions in the upstream
//! runtime's `litert_api.h`), and declaring only what is called keeps barz off LiteRT's
//! header tree. Linked against the `litert` package the flake provides.
