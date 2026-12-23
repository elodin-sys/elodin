# Public Docs

Elodin Documentation is statically built using:    

[Zola](https://www.getzola.org/): Static site generator and server
[Tera](https://keats.github.io/tera/): Templating engine for Zola
[AdiDoks](https://adidoks.org/): This was initially built on top of AdiDoks, a modern documentation theme, which is a port of the Hugo theme [Doks](https://github.com/h-enk/doks) for Zola.
[Bootstrap](https://icons.getbootstrap.com/): AdiDoks is built on Bootstrap

*note: The styles and templates have been heavily modified since AdiDoks, and will not always be recognizable.*

Inspired by the presentation of these documentation sites, albeit a work in progress:     
[Oxide](https://docs.oxide.computer/guides/introduction)    
[Rerun](https://rerun.io/docs/getting-started/what-is-rerun)

### Development

```sh
brew install zola
cd docs/public
zola serve
```

### CLI reference

Regenerate the command reference from the repo root:

```sh
cargo run --release --package elodin -- --markdown-help
```

Put that output into `content/reference/elodin-cli.md`, replacing everything below the front matter. Keep the `+++` block at the top of the file.

### Video Encoding

```sh
./justfile <path/to/video>
```

### Examples Gallery

Add a card to `/home/examples/` in two steps:

1. Encode an 8-second looping AV1 clip and WebP poster from an Elodin Editor recording (or drop a static image under `static/assets/examples/`):

```sh
just encode-tile my-example path/to/recording.mov 0 8
```

This writes `static/assets/examples/my-example.av1.mp4` and `static/assets/examples/my-example.webp`.

2. Append an entry to [`data/examples.toml`](./data/examples.toml):

```toml
[[examples]]
title = "My Example"
description = "Short 1-2 line summary of the simulation."
video = "assets/examples/my-example.av1.mp4" # or use `image = "..."` instead
poster = "assets/examples/my-example.webp"
url = "https://github.com/owner/repo/blob/main/README.md"
```

Cards are tagged `Official` automatically when `url` starts with `https://github.com/elodin-sys/elodin/`, and `Community` otherwise. Run `zola serve` to preview.

### Deployment
see [DEPLOYMENT.md](./DEPLOYMENT.md)
