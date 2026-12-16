# barz

A small Rust runtime for on-device generative models: pure inference for any model, and
conversation, tools and retrieval for language and vision-language models. LiteRT is the
first backend; MLX and others follow. Built with Nix and gated by
[provable](https://github.com/breathe/provable), model conversions included.

Early: see [docs/design.md](docs/design.md) for what is built and what is designed.

```bash
nix develop
provable check
```

## License

MIT or BSD-3-Clause, at your option ([LICENSE](LICENSE)).
