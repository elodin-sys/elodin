# Contributing to Elodin

Thanks for your interest in Elodin. We love seeing students, researchers, and engineers build simulations and flight software with it. To keep this monorepo manageable for a small team, we channel most community work into standalone projects and keep pull requests tightly scoped.

## Build with Elodin

If you want to learn Elodin or build something ambitious with it, pick one of our [`Ready` + `Truth Grounded` example issues](https://github.com/elodin-sys/elodin/issues?q=is%3Aissue+state%3Aopen+label%3AReady+label%3A%22Truth+Grounded%22). Each issue includes a `PRIMER.md` guide and real-world flight data to check your simulation against.

Build your project in your own repository using Elodin (see the [quickstart](https://docs.elodin.systems) to install Elodin, or [`README.md`](./README.md) to build from source). When you have something working or want feedback, share it:

- **Get featured on the [Examples gallery](https://docs.elodin.systems/home/examples/).** We showcase standalone community projects right alongside Elodin's official simulations on the docs site. Once your repo has a `README.md` and an Elodin Editor screenshot or looping AV1 recording (see `encode-tile` in [`docs/public/justfile`](./docs/public/justfile)), open a PR adding an entry to [`docs/public/data/examples.toml`](./docs/public/data/examples.toml).
- Comment on the matching GitHub issue with a link to your repo, a writeup, and Elodin Editor screenshots, recordings, or a WASM link.
- Post it in [GitHub Discussions (Show and tell)](https://github.com/elodin-sys/elodin/discussions/categories/show-and-tell) or the [Elodin Discord](https://discord.gg/2XymNRBjfA).

Please do not open pull requests to add or modify projects under [`examples/`](./examples). The built-in examples are scoped to showcase and test specific API features, and we keep that set small on purpose. If you want your simulation featured by Elodin, add it to the [Examples gallery](https://docs.elodin.systems/home/examples/) instead so it stays front and center while living in your own repository.

## Pull requests

Open an issue for bug reports. We accept pull requests for three things:

- **Bug fixes** for issues you hit while using Elodin.
- **Ergonomics improvements** discovered in a downstream project.
- **Community showcase entries** in [`docs/public/data/examples.toml`](./docs/public/data/examples.toml) featuring your standalone project on the [Examples gallery](https://docs.elodin.systems/home/examples/).

For code PRs, mainline a fix or improvement that came out of another project repository. Keep changes small and focused, follow the Nix development setup in [`README.md`](./README.md), and note the project or reproduction that surfaced the issue. Run the relevant checks inside `nix develop` before opening a PR (`cargo fmt`, `cargo clippy -- -Dwarnings`, `cargo test`, and `ruff` for Python).

We close PRs for new projects under `examples/`, speculative features, drive-by refactors, and unrequested cleanup.

## Show your work in the Elodin Editor

Use the Elodin Editor to present results in both pull requests and standalone projects. The Editor has 3D viewports and telemetry graphs configured via [schematics](https://docs.elodin.systems/reference/schematic/), and it is the only visualization tool we want to review against.

Show your results with:

- **Screenshots** of the Elodin Editor showing your 3D view and telemetry graphs.
- **Video recordings** of playback or live runs in the Editor.
- **WASM deployments** of the browser Editor (see [`apps/elodin-web/README.md`](./apps/elodin-web/README.md)) pointed at a hosted database so anyone can inspect and scrub through a recording in the browser.

Do not use other visualization tools, external charts, AI-generated web apps, or half-baked simulation front ends to showcase your work. We do not want to try to understand another viewer when Elodin ships its own, and we will ask you to switch to the Elodin Editor before reviewing a PR.

If the Editor cannot display something your project needs, open an issue or send an ergonomics PR to improve it instead of building a throwaway front end around it.

## AI policy

You are free to use any tools you want when contributing to Elodin: LLMs, coding agents, AI reviewers, linters, or even `vim`. All contributions follow one rule:

**Your code, commit messages, PR description, and documentation must not look like they were written by an LLM.**

In practice, you have to convince us a human wrote your PR. Pull requests that read like unreviewed model output or AI babble will be closed under this policy (even if you typed them by hand in a cabin with no internet). Repeated violations may result in a ban from the repository.

### Staying compliant

- Read everything your model generates and rewrite any part that feels like LLM prose, over-abstracted boilerplate, or filler comments. If you cannot explain why a line is there, cut it or rewrite it until you can.
- You are welcome to try prompting your way around this, though in our experience model output still needs a human rewrite before it looks normal.
- Disclosing AI use is allowed, but reviewers will go in skeptical and your PR still has to pass the same bar.

### Why we have this rule

- Reviewing walls of AI slop burns engineering time we would rather spend building Elodin.
- Engineers should understand the code they ask maintainers to own. Rewriting model output forces you to read and verify every line.
- We want small, clear, idiomatic changes rather than speculative wrappers and robotic prose.

This policy is inspired by [Mycelium's AI Policy](https://github.com/hawkw/mycelium/commit/b77e854bcbbe7c64f644e4c6ceeaebb74c80c79a).

## Signing Commits

Contributors are encouraged to sign their commits so they appear as **Verified** on GitHub. 

### Check SSH Key

Check for an SSH key.

```sh
cat ~/.ssh/id_ed25519.pub
```

If you don't already have an SSH key, generate one:

```sh
ssh-keygen -t ed25519 -C "your-email@example.com"
```

> [!TIP]
> If your SSH key is new, I encourage you to switch from HTTPS to SSH for git sources. It will obviate the repeated password requests that sometimes plague HTTPS git sources.

### Configure Git

Configure Git to automatically sign commits:

```sh
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
```

### Register Your Signing Key

Copy your public key to the clipboard using the appropriate command for your platform:

| Platform | Command |
|---|---|
| Linux (Wayland) | `wl-copy < ~/.ssh/id_ed25519.pub` |
| Linux (X11) | `xclip -selection clipboard < ~/.ssh/id_ed25519.pub` |
| macOS | `pbcopy < ~/.ssh/id_ed25519.pub` |
| Windows (PowerShell) | `Get-Content ~/.ssh/id_ed25519.pub \| Set-Clipboard` |

> [!NOTE]
> On Linux, you may need to install `wl-clipboard` or `xclip`.

Go to [GitHub → SSH and GPG keys](https://github.com/settings/keys), select **New SSH key**, choose **Signing Key** as the key type, and paste your public key.

You must register the key as a signing key even if it is already registered as an authentication key.

### Verify

Commit and push as usual. Your commits should now display the **Verified** badge on GitHub.

## License

By contributing to Elodin, you agree that your contributions will be licensed under the [Apache License, Version 2.0](./LICENSE-APACHE2) and [MIT License](./LICENSE-MIT).
