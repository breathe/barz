# barz

A small Rust runtime for on-device generative models: pure inference for any model, and
conversation, tools and retrieval for language and vision-language models. LiteRT is the
first backend; MLX and others follow. Built with Nix and gated by
[provable](https://github.com/breathe/provable), model conversions included.

Early: [docs/design.md](docs/design.md) is what barz is meant to be, [docs/how_it_works.md](docs/how_it_works.md) how it works now, [docs/status.md](docs/status.md) where it falls short, and [docs/decisions.md](docs/decisions.md) why it is as it is.

```bash
nix develop
provable prove
```

## License

MIT or BSD-3-Clause, at your option ([LICENSE](LICENSE)).
