# Installation

## From PyPI

Install from [PyPI](https://pypi.org/project/agent6) with [uv](https://docs.astral.sh/uv/getting-started/installation/) or [pipx](https://pipx.pypa.io/stable/how-to/install-pipx.html):

=== "uv"

    ```sh
    uv tool install agent6
    uv tool update-shell    # only if the directory of `agent6` (normally ~/.local/bin) is not on PATH
    ```

=== "pipx"

    ```sh
    pipx install agent6
    pipx ensurepath         # only if the directory of `agent6` (normally ~/.local/bin) is not on PATH
    ```

Restart the shell after a `PATH` change.
Both tools install agent6 outside your projects.
By default, a run refuses to start from an agent6 installed inside its workspace, such as a project's own `.venv` ([Security](security.md#commands-and-environment)).

## Check the install

```sh
agent6 --version
cd your-project
agent6 check            # sandbox (isolation, boundaries, probes), config (provider keys, git version), MCP, verify
agent6 check sandbox    # the isolation level a run will use; probes the jail under full or partial
agent6 check verify     # infers a gate or checks its first executable, without running it
```

## Shell completion

```sh
agent6 completions                 # install or refresh for the detected shell
agent6 completions fish            # or name the shell: bash, zsh, fish or xonsh
agent6 completions bash --print    # print the script, for eval or a dotfiles repository
```

## Requirements

- Python 3.13 or newer
- git 2.47 or newer
- One [provider](providers.md): Anthropic, any OpenAI-compatible endpoint (a local one needs no key), a ChatGPT subscription, or a Claude Code login (`agent6 connect claude`)
- For the sandbox, Linux on x86_64 or aarch64, as recent as Debian 13 or Ubuntu 26.04 LTS
- `tree-sitter-language-pack` ships wheels for glibc 2.34 and newer on x86_64 and aarch64, and for macOS 15 and newer on Apple silicon.
  Without a wheel, installation builds it with maturin and needs a Rust toolchain.

## Platforms

- **Ubuntu**: AppArmor (`kernel.apparmor_restrict_unprivileged_userns = 1`) blocks the unprivileged user namespaces that `full` `sandbox.isolation` needs.
  Run `agent6 system apparmor install` or set the sysctl to `0`.
  `agent6 system apparmor remove` removes the profile, not the sysctl setting.
- **Debian**: unprivileged user namespaces are on by default.
- **macOS** (Apple silicon only): macOS has no local sandbox, and `sandbox.isolation = "auto"` resolves to `none` with a warning.
    - The PyPI wheel includes the native command supervisor for local sessions at `agent6/sandbox/_bin/agent6-launcher`.
    - `agent6 check sandbox` checks the supervisor handshake without running a command.
      The jail check still fails for `auto` (exit 1) and warns for explicit `none` (exit 0 unless another check fails).
    - Run agent6 on Linux for a local jail or choose [`sandbox.isolation = "container"`](cli.md#commands-inside-a-dev-container) for commands in a Linux dev container.
- **Windows**: use WSL.
- **Other architectures**: `auto`, `full` and `partial` behave as on macOS.
- **Older Linux releases**: not supported.

[Security](security.md#sandbox) states what each isolation level runs on and enforces.

## Tools on PATH

Outside a container, commands search the `PATH` agent6 started with.
They then search the folders in this list that exist and are not already on `PATH`: `/usr/bin`, `/bin`, `/usr/local/bin`, `/usr/local/sbin`, `~/.local/bin`, `~/.cargo/bin`, `/opt/homebrew/bin`, `/snap/bin`, then the wheel's `rg` folder.
Under `partial` and `full`, commands see a folder outside `/usr`, `/bin`, `/sbin`, `/lib` and `/lib64` only if a grant or a `sandbox.tool_paths` folder covers it.
Snap programs do not start in a jail.
For a link to a tool, add the target folder to `sandbox.tool_paths` when `agent6 check sandbox` recommends it.

Start agent6 from a shell where the tool is active.
Add the settings once per installation or environment.

| Tool manager | Command |
|---|---|
| nvm | `agent6 config add sandbox.tool_paths "${NVM_BIN%/bin}"` |
| pyenv | `agent6 config add sandbox.extra_read_paths "$(pyenv root)"` |
| pyenv, where that folder is not `~/.pyenv` | also `export PYENV_ROOT="$(pyenv root)"` in the shell that starts agent6, and `agent6 config add sandbox.pass_env PYENV_ROOT` |
| conda | `agent6 config add sandbox.tool_paths "$CONDA_PREFIX"` |
| conda, for tools that read `CONDA_PREFIX` | also `agent6 config add sandbox.pass_env CONDA_PREFIX` |
| A virtualenv outside the checkout | from the checkout: `agent6 config add --repo sandbox.tool_paths "$VIRTUAL_ENV"` and `agent6 config add --repo sandbox.pass_env VIRTUAL_ENV`. If its Python lies elsewhere (pyenv, conda), add that installation too. |
| rustup | the [Rust toolchain setup](security.md#commands-and-environment) |

```sh
agent6 check sandbox                        # search order and links in the tool folders
agent6 exec --new -- python --version       # tests the interpreter
agent6 exec --new -- cargo test --offline   # tests cargo before a run
```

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

Set `AGENT6_RIPGREP_FETCH=1` when building to download the pinned `rg`; without a bundled `rg`, agent6 looks for `rg` on `PATH`.

`AGENT6_JAIL_BIN` overrides the launcher path.
To build a local supervisor separately on the Mac, run `cargo build --release --locked --manifest-path src/agent6/jail/Cargo.toml` and set `AGENT6_JAIL_BIN` to the absolute path of `src/agent6/jail/target/release/agent6-jail`.

### Static launcher

For [container commands](cli.md#commands-inside-a-dev-container), match the static Linux launcher to the container's architecture (`x86_64` or `aarch64`).
The Linux PyPI wheel bundles a static musl `agent6-jail` for its architecture.
The macOS PyPI wheel bundles both `agent6-jail-x86_64` and `agent6-jail-aarch64`.
Unset `AGENT6_JAIL_BIN` to use the bundled launcher.
With a macOS source install, set it to a matching static Linux build instead of the local supervisor.

To build the static launcher on Linux for the same architecture:

```sh
target="$(uname -m)-unknown-linux-musl"
rustup target add "$target"
AGENT6_JAIL_TARGET="$target" uv sync --reinstall-package agent6
```
