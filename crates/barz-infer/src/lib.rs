//! Pure inference, below any notion of text: load a model, inspect its signatures and
//! tensors, run it. Models that are not language models stop here. The `Backend` trait
//! that generation drives lives here too (docs/design.md, "Backends").
