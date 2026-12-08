# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Install a folder into the data directory from a source the operator names.

`skills install` and `machine install` share it: the git clone, the staged swap and the
install record, which `update` reads to fetch from the same source again. The record of
`<store>/<name>/` is `<store>/.origin/<name>.toml`: beside the folder, so the folder holds only
what was installed, and under a dot name, which the name rule refuses as a skill or a machine.
Nothing fetched is executed.
"""

from __future__ import annotations

import dataclasses
import datetime
import pathlib
import re
import shutil
import subprocess
import tomllib

from agent6 import errors, paths, portable
from agent6.vcs.git import policy as git_policy

ORIGIN_DIR = ".origin"


@dataclasses.dataclass(frozen=True, slots=True)
class Origin:
    """The install record of one installed folder.

    Attributes:
        url: The source as the operator gave it without the credential typed into it,
            or its resolved path for a local one.
        kind: How the source was read, such as `git` or `dir`.
        source_sha: The cloned commit, or "".
        fetched_at: The install time, UTC.
        sha256: The digest of the installed content, as its installer computes it.
    """

    url: str
    kind: str
    source_sha: str
    fetched_at: str
    sha256: str


# The authority (RFC 3986) as text: `urlsplit` raises on a broken IPv6 host and drops a tab.
_AUTHORITY = re.compile(r"\s*([A-Za-z][A-Za-z0-9+.-]*)://([^/?#]*)")


def without_credential(url: str) -> str:
    """Return a source without its URL's password, and an http(s) URL without its user too.

    A token is typed as either the user or the password of an http(s) URL. The record and
    every line that names a source use this form; only the fetch takes the URL as typed.

    Args:
        url: The source as typed.

    Returns:
        The source in that form.
    """
    found = _AUTHORITY.match(url)
    if found is None:
        return url
    userinfo, at, host = found[2].rpartition("@")
    if not at:
        return url
    user = "" if found[1].lower() in ("http", "https") else userinfo.partition(":")[0]
    start, end = found.span(2)
    return url[:start] + (f"{user}@{host}" if user else host) + url[end:]


def record_path(folder: pathlib.Path) -> pathlib.Path:
    """Return the install record of an installed folder: `.origin/<name>.toml` beside it."""
    return folder.parent / ORIGIN_DIR / f"{folder.name}.toml"


def read_origin(folder: pathlib.Path) -> Origin | None:
    """Return the folder's install record, or None when it has none or it does not parse."""
    p = record_path(folder)
    if not p.is_file():
        return None
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return Origin(
        **{f.name: str(raw.get(f.name, "")) for f in dataclasses.fields(Origin)},
    )


def short_source(url: str) -> str:
    """Return a compact label for a source: no credential, URL scheme or `.git`, `$HOME` as `~`.

    A record written with its credential is labelled without it.

    Args:
        url: The source.

    Returns:
        The label.
    """
    url = without_credential(url).removesuffix(".git")
    for scheme in ("https://", "http://", "ssh://", "git://"):
        if url.startswith(scheme):
            url = url[len(scheme) :]
            break
    return paths.home_contracted(url)


def publish_staged(
    staging: pathlib.Path,
    target: pathlib.Path,
    *,
    url: str,
    kind: str,
    source_sha: str,
    sha256: str,
) -> None:
    """Swap the fully built staging folder into place with its install record.

    The old install goes only now. The record is written first, under the staging folder's
    name, and renamed into place last: a failed write changes nothing. A staging name starts
    with a dot, which the name rule refuses, so a crash's leftover is never read as installed.

    Args:
        staging: The built folder, beside the target.
        target: The installed folder.
        url: The source; the record holds it without a credential typed into it.
        kind: How the source was read.
        source_sha: The cloned commit, or "".
        sha256: The digest of the installed content.

    Raises:
        OSError: The record could not be written or the folder could not be swapped in.
    """
    fetched = datetime.datetime.now(tz=datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = {
        "url": without_credential(url),
        "kind": kind,
        "source_sha": source_sha,
        "fetched_at": fetched,
        "sha256": sha256,
    }
    # An unescaped value leaves a record that does not parse, and `update` loses its source.
    body = "".join(
        f"{key} = {portable.toml_basic_string(value)}\n" for key, value in fields.items()
    )
    record = record_path(target)
    paths.mkdir_for_real_user(record.parent)
    pending = record.with_name(f"{staging.name}.toml")
    try:
        pending.write_text(body, encoding="utf-8")
        paths.chown_to_real_user(pending)
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    except OSError:
        pending.unlink(missing_ok=True)
        raise
    pending.replace(record)


def remove(folder: pathlib.Path) -> None:
    """Delete an installed folder and its install record.

    The record goes first: one that outlived its folder would give a later folder of that
    name its source.

    Args:
        folder: The installed folder.
    """
    record_path(folder).unlink(missing_ok=True)
    shutil.rmtree(folder)


def git_clone(url: str, dest: pathlib.Path) -> str:
    """Shallow-clone an operator-chosen URL; nothing in it is executed.

    Args:
        url: The repository URL.
        dest: The clone's directory.

    Returns:
        The clone's HEAD sha.

    Raises:
        OperatorError: git is missing or the clone failed.
    """
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", "--", url, str(dest)],
            env=git_policy.git_environment(),
            check=True,
            capture_output=True,
            text=True,
        )
        head = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            env=git_policy.git_environment(),
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise errors.OperatorError("git not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        note = git_policy.unsupported_note()
        lead = f"{note}\n" if note else ""
        message = f"{lead}git clone of {without_credential(url)} failed: {exc.stderr.strip()}"
        raise errors.OperatorError(message) from exc
    return head.stdout.strip()
