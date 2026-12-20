"""Validate launcher bytes and prove the shared workspace without following symlinks."""

from __future__ import annotations

import contextlib
import os
import pathlib
import secrets
import stat
import struct

from agent6.sandbox import jail_launcher, jail_session

# ELF machine numbers by `uname -m` of a container that has a launcher.
_MACHINES = {"x86_64": 62, "aarch64": 183}
_BIN = pathlib.Path(__file__).resolve().parent / "_bin"

# Only byte count and architecture are positional arguments; no command or workspace is shell text.
BOOTSTRAP = """\
set -eu
# Subshell assignments cannot overwrite inherited exported variables in the launcher.
(
    for utility in uname mktemp head chmod; do
        command -v "$utility" >/dev/null 2>&1 || {
            printf 'agent6 bootstrap requires %s\\n' "$utility" >&2
            exit 1
        }
    done
    architecture=$(uname -m)
    [ "$architecture" = "$2" ] || {
        printf 'agent6 launcher architecture %s does not match target %s\\n' \\
            "$2" "$architecture" >&2
        exit 1
    }
)
# Positional state is byte count, saved umask, then installation path.
set -- "$1" "$(umask)"
umask 077
set -- "$@" "$(mktemp -d /tmp/a6.XXXXXXXX)"
[ -n "$3" ] || exit 1
cd -P "$3"
set -C
head -c "$1" > launcher
chmod 500 launcher
umask "$2"
printf '{"installed":true}\\n'
exec ./launcher --installed
"""


def _select(architecture: str) -> tuple[pathlib.Path, str]:
    """Return the first launcher found for a container, and the refusal naming the paths tried.

    The lookup takes `AGENT6_JAIL_BIN`, else the bundled `agent6-jail-<architecture>`, else the
    host's bundled `agent6-jail`.

    Args:
        architecture: The container's `uname -m`.

    Returns:
        The launcher path and the refusal to raise when its ELF machine does not match.

    Raises:
        jail_launcher.JailUnavailableError: The architecture has no launcher,
            or no candidate exists.
    """
    if architecture not in _MACHINES:
        raise jail_launcher.JailUnavailableError(
            f"container architecture {architecture[:100]!r} has no agent6-jail launcher;"
            " launchers exist for x86_64 and aarch64"
        )
    override = os.environ.get("AGENT6_JAIL_BIN")
    names = (f"agent6-jail-{architecture}", "agent6-jail")
    candidates = (pathlib.Path(override),) if override else tuple(_BIN / name for name in names)
    selected = next((path for path in candidates if path.is_file()), None)
    tried = candidates if selected is None else candidates[: candidates.index(selected) + 1]
    unfit = (
        f"no agent6-jail launcher fits container architecture {architecture};"
        f" tried {', '.join(map(str, tried))}"
    )
    if selected is None:
        raise jail_launcher.JailUnavailableError(unfit)
    return selected, unfit


def launcher(architecture: str) -> bytes:
    """Select and validate the container's static ELF before any target-side installation.

    Args:
        architecture: The container's `uname -m`.

    Returns:
        The immutable bytes to transfer.

    Raises:
        jail_launcher.JailUnavailableError: The binary is absent, dynamic,
            malformed or incompatible.
    """
    selected, unfit = _select(architecture)
    try:
        with selected.open("rb") as stream:
            data = stream.read(32 * 1024 * 1024 + 1)
        if not 64 <= len(data) <= 32 * 1024 * 1024 or data[:7] != b"\x7fELF\x02\x01\x01":
            raise jail_launcher.JailUnavailableError(
                "invalid 64-bit little-endian ELF header or size"
            )
        kind, machine = struct.unpack_from("<HH", data, 16)
        if machine != _MACHINES[architecture]:
            raise jail_launcher.JailUnavailableError(f"{unfit} (built for another architecture)")
        if kind not in (2, 3):
            raise jail_launcher.JailUnavailableError("ELF is not an executable")
        offset = struct.unpack_from("<Q", data, 32)[0]
        size, count = struct.unpack_from("<HH", data, 54)
        if size != 56 or not count or offset < 64 or offset + size * count > len(data):
            raise jail_launcher.JailUnavailableError("invalid ELF program headers")
        for index in range(count):
            entry = offset + index * size
            segment = struct.unpack_from("<I", data, entry)[0]
            start = struct.unpack_from("<Q", data, entry + 8)[0]
            length = struct.unpack_from("<Q", data, entry + 32)[0]
            if start + length > len(data):
                raise jail_launcher.JailUnavailableError("truncated ELF segment")
            if segment == 3:
                raise jail_launcher.JailUnavailableError(
                    "launcher has an ELF interpreter; a static musl build is required"
                )
            if segment == 2:
                if length % 16:
                    raise jail_launcher.JailUnavailableError("invalid ELF dynamic segment")
                if any(
                    struct.unpack_from("<Q", data, p)[0] == 1
                    for p in range(start, start + length, 16)
                ):
                    raise jail_launcher.JailUnavailableError(
                        "launcher needs shared libraries; a static musl build is required"
                    )
    except (OSError, struct.error) as exc:
        raise jail_launcher.JailUnavailableError(f"container launcher refused: {exc}") from exc
    return data


def _directory_fd(path: pathlib.Path) -> int:
    """Open an absolute directory without following symlinks in any component.

    Args:
        path: The host workspace path.

    Returns:
        An owned directory descriptor.

    Raises:
        jail_launcher.JailUnavailableError: The path is not absolute or contains parent traversal.
        OSError: A directory component cannot be opened without following symlinks.
    """
    if not path.is_absolute() or ".." in path.parts:
        raise jail_launcher.JailUnavailableError("workspace mapping needs an absolute directory")
    # O_PATH needs search permission on each ancestor; the O_RDONLY fallback also needs read.
    flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except OSError:
        os.close(fd)
        raise


def _read_nonce(probe_fd: int) -> bytes:
    """Read the target's nonce from a regular file without following a symlink.

    Args:
        probe_fd: The retained probe directory.

    Returns:
        At most 65 bytes, one more than a nonce.

    Raises:
        jail_launcher.JailUnavailableError: The nonce is not a regular file or changed while opened.
        OSError: The nonce cannot be opened or read.
    """
    if hasattr(os, "O_PATH"):
        # O_PATH avoids device open handlers; /proc/self/fd reopens the pinned inode.
        nonce_fd = os.open("target", os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=probe_fd)
        try:
            if not stat.S_ISREG(os.fstat(nonce_fd).st_mode):
                raise jail_launcher.JailUnavailableError(
                    "workspace mapping nonce is not a regular file"
                )
            fd = os.open(f"/proc/self/fd/{nonce_fd}", os.O_RDONLY | os.O_CLOEXEC)
            with os.fdopen(fd, "rb") as stream:
                return stream.read(65)
        finally:
            os.close(nonce_fd)
    # No O_PATH: a swap between lookups can open a special file once; O_NONBLOCK|O_NOCTTY bound it.
    first = os.stat("target", dir_fd=probe_fd, follow_symlinks=False)
    if not stat.S_ISREG(first.st_mode):
        raise jail_launcher.JailUnavailableError("workspace mapping nonce is not a regular file")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC
    with os.fdopen(os.open("target", flags, dir_fd=probe_fd), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise jail_launcher.JailUnavailableError(
                "workspace mapping nonce is not a regular file"
            )
        if not os.path.samestat(first, opened):
            raise jail_launcher.JailUnavailableError(
                "workspace mapping nonce changed while it was opened"
            )
        return stream.read(65)


def _remove_empty_directory(parent_fd: int, name: str, directory_fd: int) -> None:
    """Remove a still-matching name without following or emptying a substituted directory.

    Args:
        parent_fd: The retained parent directory.
        name: The published directory entry.
        directory_fd: The retained child directory.
    """
    with contextlib.suppress(FileNotFoundError):
        entry = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if os.path.samestat(entry, os.fstat(directory_fd)):
            os.rmdir(name, dir_fd=parent_fd)


def prove_mapping(session: jail_session.JailSession, root: pathlib.Path) -> None:
    """Exchange two independent nonces through retained no-follow directory descriptors.

    Args:
        session: The prepared target channel.
        root: The host workspace.

    Raises:
        jail_launcher.JailUnavailableError: The target cannot exchange nonces
            through the shared mapping.
        OSError: A host-side probe operation failed.
    """
    name = ".agent6-probe-" + secrets.token_hex(16)
    staging = ".agent6-stage-" + secrets.token_hex(16)
    nonce = secrets.token_hex(32)
    with contextlib.ExitStack() as stack:
        # A spelling through a symlink (macOS /tmp, /var) resolves once; the walk follows none.
        root_fd = _directory_fd(root.resolve(strict=True))
        stack.callback(os.close, root_fd)
        os.mkdir(staging, mode=0o700, dir_fd=root_fd)
        staging_fd = os.open(
            staging, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=root_fd
        )
        stack.callback(os.close, staging_fd)
        info = os.fstat(staging_fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o777 != 0o700:
            raise jail_launcher.JailUnavailableError(
                "workspace probe staging directory is not private"
            )
        stack.callback(_remove_empty_directory, root_fd, staging, staging_fd)
        # A substituted private parent is safe: never chmod it or remove its existing entries.
        os.mkdir(name, mode=0o700, dir_fd=staging_fd)
        probe_fd = os.open(
            name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=staging_fd
        )
        stack.callback(os.close, probe_fd)
        stack.callback(_remove_empty_directory, staging_fd, name, probe_fd)
        stack.callback(_remove_empty_directory, root_fd, name, probe_fd)
        os.fchmod(probe_fd, 0o777)
        os.rename(name, name, src_dir_fd=staging_fd, dst_dir_fd=root_fd)
        try:
            fd = os.open(
                "host", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=probe_fd
            )
            with os.fdopen(fd, "w") as stream:
                os.fchmod(fd, 0o644)
                stream.write(nonce)
            expected = session.prove_mapping(name, nonce)
            if _read_nonce(probe_fd) != expected.encode():
                raise jail_launcher.JailUnavailableError(
                    "workspace mapping returned a different target nonce"
                )
        finally:
            for entry in ("host", "target"):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(entry, dir_fd=probe_fd)
