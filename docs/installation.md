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

Both tools install agent6 outside your projects.
By default, a run refuses to start from an agent6 installed inside its workspace, such as a project's own `.venv` ([Security](security.md#4-commands-and-environment)).
If the directory containing the `agent6` command (normally `~/.local/bin`) is not on your `PATH`, add it:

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

Install or refresh completion for the detected shell, or specify `bash`, `zsh`, `fish` or `xonsh`:

```sh
agent6 completions
```

To print the script for `eval` or a dotfiles repository without installing it, use `agent6 completions bash --print`.

## Check the install

```sh
agent6 --version
agent6 check                # sandbox (isolation, boundaries, probes), config (provider keys, git version), MCP, verify
```

`agent6 check sandbox` reports the isolation level a run will use and probes the jail under `full` or `partial`.
`agent6 check verify` infers a gate or checks its first executable without running it.
For rustup's `cargo`, follow the [Rust toolchain setup](security.md#rust-toolchains).

## Requirements

- Python 3.13 or newer
- git 2.47 or newer
- One provider: Anthropic, any OpenAI-compatible endpoint (a local one needs no key), a ChatGPT subscription, or a Claude Code login (`agent6 connect claude`)
- For the sandbox, Linux on x86_64 or aarch64, as recent as Debian 13 or Ubuntu 26.04 LTS

## Platforms

- **Ubuntu**: AppArmor (`kernel.apparmor_restrict_unprivileged_userns = 1`) blocks the unprivileged user namespaces that `full` `sandbox.isolation` needs.
  Run `agent6 system apparmor install` or set the sysctl to `0`.
  `agent6 system apparmor remove` removes the profile, not the sysctl setting.
- **Debian**: unprivileged user namespaces are on by default.
- **Kernels without user namespaces, or before Linux 5.12**: they cannot run `full`, and `sandbox.isolation = "auto"` falls back to `partial` with Landlock, or `none` without it.
- **macOS** (Apple silicon only): macOS has no local sandbox.
    - `sandbox.isolation = "auto"` resolves to `none` with a warning: local commands have your filesystem, process and network access.
      With `sandbox.run_commands = "allow"`, the interactive CLI asks once before starting an unconfined run.
    - The PyPI wheel includes the native command supervisor for local sessions at `agent6/sandbox/_bin/agent6-launcher`.
      [Cleanup](security.md#owned-process-cleanup) targets the command's process group, not descendants that leave it.
      Local commands require `sandbox.memory_limit_mib = -1` (no cap).
    - `agent6 check sandbox` checks the supervisor handshake without running a command.
      The jail check still fails for `auto` (exit 1) and warns for explicit `none` (exit 0 unless another check fails).
    - Explicit `full` and `partial` refuse before execution.
      Run agent6 on Linux for a local jail or choose [`sandbox.isolation = "container"`](cli.md#commands-inside-a-dev-container) for commands in a Linux dev container.
      Under both `none` and `container`, agent6's own [git](security.md#7-git) runs on the Mac, outside any jail.
- **Windows**: use WSL.
- **Other architectures**: `auto`, `full` and `partial` behave as on macOS.
- **Older Linux releases**: not supported.
- **No `tree-sitter-language-pack` wheel**: installation builds it with maturin and needs a Rust toolchain.
  It ships wheels for glibc 2.34 and newer on x86_64 and aarch64, and for macOS 15 and newer on Apple silicon.

The [security model](security.md) describes what each isolation level enforces.

## From source

Install a Rust toolchain with `cargo` on `PATH` before building from source.
The build compiles `agent6-jail` on Linux or `agent6-launcher` on Apple silicon, including for editable installs.
Without Cargo, installation skips compilation and local macOS sessions need a separately built supervisor.

```sh
git clone https://github.com/agent6-dev/agent6
cd agent6
uv sync
uv run agent6 --help
```

To use the pinned `rg`, run `python3 ripgrep_fetch.py TARGET` with `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl` or `aarch64-apple-darwin` as `TARGET`; otherwise agent6 runs an `rg` from `PATH`.

`AGENT6_JAIL_BIN` overrides the launcher path.
To build a local supervisor separately on the Mac, run `cargo build --release --locked --manifest-path src/agent6/jail/Cargo.toml` and set `AGENT6_JAIL_BIN` to the absolute path of `src/agent6/jail/target/release/agent6-jail`.

For [container commands](cli.md#static-launcher), the Linux PyPI wheel supplies a static `agent6-jail` for its architecture.
On macOS, only the PyPI wheel bundles both static Linux launchers, `agent6-jail-x86_64` and `agent6-jail-aarch64`.
Unset `AGENT6_JAIL_BIN` to use the bundled launcher for the container's architecture.
With a macOS source install, set it to a matching static Linux build instead of the local supervisor.
