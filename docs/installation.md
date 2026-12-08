# Installation

## From PyPI

Install from [PyPI](https://pypi.org/project/agent6) with [uv](https://docs.astral.sh/uv/getting-started/installation/) or [pipx](https://pipx.pypa.io/stable/how-to/install-pipx.html):

=== "uv"

    ```sh
    uv tool install agent6
    ```

=== "pipx"

    ```sh
    pipx install agent6
    ```

Both install agent6 outside your projects and put the `agent6` entry point in `~/.local/bin`.
A run refuses to start from an agent6 installed inside its workspace, such as a project's own `.venv` ([Security](security.md#4-commands-and-environment)).
If that directory is not on your `PATH`:

=== "uv"

    ```sh
    uv tool update-shell
    ```

=== "pipx"

    ```sh
    pipx ensurepath
    ```

Restart the shell afterwards.

## Shell completion

- rerunning is safe and refreshes it

```sh
agent6 completions          # or: agent6 completions bash|zsh|fish|xonsh
```

- `--print bash` emits the script instead, for `eval` or a dotfiles repo

## Check the install

```sh
agent6 --version
agent6 check                # sandbox (isolation, boundaries, probes), config (provider keys, git version), MCP, verify
```

`agent6 check sandbox` runs the jail through live probes and reports the isolation level a run will use on your kernel.
`agent6 check verify` infers a gate or checks its first executable without running it.
For rustup's `cargo`, follow the [Rust toolchain setup](security.md#rust-toolchains).

## Requirements

- Python 3.13 or newer
- A Rust toolchain where `tree-sitter-language-pack` has no wheel (it ships wheels for glibc 2.34 and newer on x86_64 and aarch64 and for macOS 15 and newer on Apple silicon, and builds with maturin elsewhere)
- git 2.47 or newer
- One provider: Anthropic, any OpenAI-compatible endpoint (a local one needs no key), a ChatGPT subscription, or a Claude Code login (`agent6 connect claude`)
- A Linux release as recent as Debian 13 or Ubuntu 26.04 LTS; older ones are not supported
- Linux on x86_64 or aarch64 for the sandbox
- On a Mac, Apple silicon; Intel Macs are not supported
- Unprivileged user namespaces for `full` `sandbox.isolation`
- A Rust toolchain to build from source (the PyPI wheels bundle the launchers: `agent6-jail` on Linux, `agent6-jail-x86_64` and `agent6-jail-aarch64` on macOS)

- On other architectures and on macOS, `sandbox.isolation = "auto"` resolves to `none`: commands run as ordinary subprocesses behind a startup warning, and an explicit `full` or `partial` refuses.
- On macOS, `sandbox.isolation = "container"` runs commands in a Linux dev container ([static launcher](#static-launcher-for-commands-inside-a-dev-container)).
- On Windows, use WSL.
- Unprivileged user namespaces are on by default on Debian
- On Ubuntu, AppArmor blocks them (`kernel.apparmor_restrict_unprivileged_userns = 1`): set it to 0, or `agent6 system apparmor install` (`agent6 system apparmor remove` removes the profile, not the sysctl setting)
- Without user namespaces `sandbox.isolation = "auto"` falls back to `partial`, and to `none` on a kernel with no Landlock.

The [security model](security.md) describes what each isolation level enforces.

## From source

```sh
git clone https://github.com/agent6-dev/agent6
cd agent6
uv sync
uv run agent6 --help
```

`AGENT6_JAIL_BIN=/path/to/agent6-jail` overrides the bundled jail binary.

## Static launcher for commands inside a dev container

Container transfer requires a static Linux launcher matching the container's architecture, x86-64 or aarch64.
Preparation asks the container for `uname -m`, then takes `AGENT6_JAIL_BIN`, else the bundled `agent6-jail-<arch>`, else the bundled host launcher `agent6-jail`.
Published Linux wheels bundle their architecture's static-musl binary as `agent6-jail`.
The macOS wheel bundles both, as `agent6-jail-x86_64` and `agent6-jail-aarch64`.
A native editable build may be dynamically linked and is valid for local execution, but container preparation refuses it.
The launcher waits on commands through `pidfd_open`: inside the container it needs Linux 5.3 and a seccomp profile that allows the call, as Docker's and Podman's defaults do, and it refuses by name without them.
To build the transferable binary from source on Linux:

```sh
target="$(uname -m)-unknown-linux-musl"
rustup target add "$target"
AGENT6_JAIL_TARGET="$target" uv sync --reinstall-package agent6
```

The target needs `/bin/sh`, `uname`, `mktemp`, `head -c`, `chmod`, executable writable `/tmp` and readable `/proc/self`.
It needs no Python, Node or Rust toolchain.
Preparation never installs dependencies, downloads a launcher or falls back to the host.
`sandbox.isolation = "container"` activates it ([Commands inside a dev container](cli.md#commands-inside-a-dev-container)).
See the [installation trust boundary](security.md#container-transport-boundary).
