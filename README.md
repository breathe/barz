# barz

Barz is a Rust runtime for on-device inference with LiteRT and, on macOS, MLX.
It supports conversation, tool calls and retrieval for language and vision-language
models. Nix builds the runtimes and converts models. [Provable](https://github.com/breathe/provable)
runs the checks.

Read [how it works](docs/how_it_works.md) or see the [design](docs/design.md),
[known gaps](docs/status.md) and [engineering decisions](docs/decisions.md).

With Nix installed, run these commands from the repository root.

```bash
nix develop
provable prove
```

## License

Most of Barz is available under MIT or BSD-3-Clause, at your option. See the
[license](LICENSE) for separately licensed crates.
