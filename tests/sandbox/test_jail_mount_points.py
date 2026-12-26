# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`full` opens each mount point below the jail's root and mounts nothing through a link.

The launcher looked a mount point up by name while the host's `/` was still its root. A link on the
way led the mount out of the jail, and an absent end was made on the host where the link led.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import subprocess
import sys
import textwrap

import pytest

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher
from tests.sandbox import test_program_lookup

# `full` has its own /tmp, where commands write: a folder no mount shows lies on this disk.
disk = test_program_lookup.disk

pytestmark = pytest.mark.needs_namespaces

_LINK = "a symbolic link is on the way to its mount point"
_NO_MOUNT = "and no mount goes through a link."
_EARLIER = f"{_LINK}, inside an earlier grant, {_NO_MOUNT} Grant the link's target."
_REMOVE = f"{_LINK}, {_NO_MOUNT} Remove the link, or the grant that shows it."
_PTMX = pathlib.Path("/dev/pts/ptmx")


@dataclasses.dataclass(frozen=True, slots=True)
class _Host:
    """The folders of one test.

    Attributes:
        base: The folder that holds the others.
        workspace: The workspace.
        held: A folder that a read grant shows at another name. A test puts links in it.
        shown: That name. Nothing is there on the host.
        real: A folder that a grant is bound from, with one file.
        outside: What the links lead to: `file` and `folder/in`. No grant shows it.
    """

    base: pathlib.Path
    workspace: pathlib.Path
    held: pathlib.Path
    shown: pathlib.Path
    real: pathlib.Path
    outside: pathlib.Path

    def policy(self, script: str = "echo ran > ran") -> kinds.JailPolicy:
        """Return a policy whose read grant shows `held` at `shown`."""
        return kinds.JailPolicy(
            cwd=self.workspace,
            argv=("sh", "-c", script),
            isolation="full",
            extra_ro_paths=(self.shown,),
            grant_sources=((self.shown, self.held),),
            timeout_s=20.0,
        )

    def assert_outside_untouched(self) -> None:
        """Nothing was made, emptied or removed where the links lead."""
        found = sorted(str(p.relative_to(self.outside)) for p in self.outside.rglob("*"))
        assert found == ["file", "folder", "folder/in"]
        assert (self.outside / "file").read_text(encoding="utf-8") == "kept\n"


def _made(base: pathlib.Path) -> _Host:
    """Make the folders of one test in a resolved folder."""
    made = _Host(base, *(base / name for name in ("top/ws", "held", "shown", "real", "outside")))
    for folder in (made.workspace, made.held, made.real, made.outside / "folder/in"):
        folder.mkdir(parents=True)
    (made.outside / "file").write_text("kept\n", encoding="utf-8")
    (made.real / "file").write_text("real\n", encoding="utf-8")
    return made


@pytest.fixture
def host(tmp_path: pathlib.Path) -> _Host:
    return _made(tmp_path.resolve())


def _refusal(host: _Host, policy: kinds.JailPolicy) -> str:
    """Return the words the launcher refuses a start with, after the ones each such refusal has."""
    refused = subprocess.run(
        [str(jail_launcher.require_jail_binary())],
        input=json.dumps(jail_launcher.policy_spec(policy)),
        capture_output=True,
        text=True,
        check=False,
        env=jail_launcher.LAUNCHER_ENV,
    )
    assert (refused.returncode, refused.stdout) == (2, ""), refused
    assert not (host.workspace / "ran").exists()
    start = "agent6-jail: rootfs setup failed: "
    assert refused.stderr.startswith(start) and refused.stderr.endswith("\n"), refused
    return refused.stderr.removeprefix(start)[:-1]


@pytest.mark.parametrize("link", ["ws", "top"], ids=["end", "on-the-way"])
def test_a_workspace_behind_a_link_of_a_grant_fails_the_start(host: _Host, link: str) -> None:
    """The workspace was mounted where the link led, and the start failed later with ENOENT."""
    shown = host.workspace.parent if link == "ws" else host.base
    (host.held / link).symlink_to(host.outside / "folder")
    refused = _refusal(
        host,
        dataclasses.replace(
            host.policy(), extra_ro_paths=(shown,), grant_sources=((shown, host.held),)
        ),
    )
    assert refused == f"workspace {host.workspace}: {_EARLIER}"
    host.assert_outside_untouched()


@pytest.mark.parametrize("name", ["spec", "scripts", "deep/spec"])
def test_a_protected_path_behind_a_link_fails_the_start(host: _Host, name: str) -> None:
    """The start worked, and the path was not protected: its mount went where the link led."""
    protected = host.workspace / "ops" / name
    if name == "scripts":
        protected.mkdir(parents=True)
    else:
        protected.parent.mkdir(parents=True)
        protected.write_text("spec\n", encoding="utf-8")
    (host.held / "spec").symlink_to(host.outside / "file")
    (host.held / "scripts").symlink_to(host.outside / "folder")
    (host.held / "deep").symlink_to(host.outside / "folder")
    refused = _refusal(
        host,
        dataclasses.replace(
            host.policy(),
            extra_ro_paths=(host.workspace / "ops",),
            grant_sources=((host.workspace / "ops", host.held),),
            extra_protect_paths=(protected,),
        ),
    )
    assert refused == f"protected path {protected}: {_REMOVE}"
    host.assert_outside_untouched()


@pytest.mark.parametrize("end", ["in", "absent"])
def test_a_write_grant_behind_a_link_fails_the_start(host: _Host, end: str) -> None:
    """The start worked without the mount, and an absent end was made on the host."""
    (host.held / "link").symlink_to(host.outside / "folder")
    grant = host.shown / "link" / end
    policy = host.policy()
    refused = _refusal(
        host,
        dataclasses.replace(
            policy,
            extra_rw_paths=(grant,),
            grant_sources=(*policy.grant_sources, (grant, host.real)),
        ),
    )
    assert refused == f"write grant {grant} (bound from {host.real}): {_EARLIER}"
    host.assert_outside_untouched()


def test_a_write_grant_at_its_own_path_is_refused_by_that_path_alone(host: _Host) -> None:
    """The refusal names the resolved path only where it is another one."""
    grant = host.shown / "link" / "data"
    grant.mkdir(parents=True)
    (host.held / "link").symlink_to(host.outside / "folder")
    refused = _refusal(host, dataclasses.replace(host.policy(), extra_rw_paths=(grant,)))
    assert refused == f"write grant {grant}: {_EARLIER}"
    host.assert_outside_untouched()


@pytest.mark.parametrize("to", ["file", "folder"])
def test_a_hidden_name_that_goes_through_a_link_masks_the_place_it_leads_to(
    host: _Host, to: str
) -> None:
    """The start failed. The real place is masked, so no name in the jail shows the file."""
    inside = host.workspace / "real"
    inside.mkdir()
    (inside / "key").write_text("key\n", encoding="utf-8")
    link = host.workspace / "link"
    link.symlink_to(inside / "key" if to == "file" else inside)
    hidden = link if to == "file" else link / "key"
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(f"wc -c < real/key; wc -c < {hidden}"), hide_paths=(hidden,)
        )
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "0\n0\n", ""), done
    assert (inside / "key").read_text(encoding="utf-8") == "key\n"


def test_a_hidden_folder_named_through_a_link_of_a_read_grant_is_empty_under_both_names(
    host: _Host,
) -> None:
    """The start failed: a mask was due at the link, and no mount goes through one."""
    (host.held / "folder").mkdir()
    (host.held / "folder/key").write_text("key\n", encoding="utf-8")
    (host.held / "link").symlink_to(host.held / "folder")
    script = f"ls -A {host.held}/folder {host.held}/link/ | grep -c key; ls {host.held}"
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(script),
            extra_ro_paths=(host.held,),
            grant_sources=(),
            hide_paths=(host.held / "link",),
        )
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "0\nfolder\nlink\n", ""), done


@pytest.mark.parametrize("to", ["file", "nothing"])
@pytest.mark.parametrize("holder", ["workspace", "held"])
def test_a_hidden_name_that_leads_to_no_mount_leaves_the_jail_without_a_mask(
    host: _Host, holder: str, to: str
) -> None:
    """The start failed. The jail does not hold what the link leads to."""
    link = getattr(host, holder) / "link"
    link.symlink_to(host.outside / to)
    shown = host.shown / "link" if holder == "held" else link
    script = f"readlink {shown}; cat {shown} 2>/dev/null || echo not there"
    done = jail.run_in_jail(dataclasses.replace(host.policy(script), hide_paths=(link,)))
    said = f"{host.outside / to}\nnot there\n"
    assert (done.returncode, done.stdout, done.stderr) == (0, said, ""), done
    host.assert_outside_untouched()


@pytest.mark.parametrize("hidden", ["key", "key/deep"], ids=["end", "on-the-way"])
def test_a_link_that_a_grant_puts_on_the_way_to_a_mask_fails_the_start(
    host: _Host, hidden: str
) -> None:
    """One grant holds the hidden path, and a second one mounted inside it a link at that place."""
    path = host.held / "folder" / hidden
    path.parent.mkdir(parents=True)
    path.write_text("key\n", encoding="utf-8")
    (host.real / "key").symlink_to(host.outside / "folder")
    policy, inner = host.policy(), host.shown / "folder"
    refused = _refusal(
        host,
        dataclasses.replace(
            policy,
            extra_ro_paths=(host.shown, inner),
            grant_sources=(*policy.grant_sources, (inner, host.real)),
            hide_paths=(path,),
        ),
    )
    assert refused == f"hidden path {inner / hidden}: {_REMOVE}"
    host.assert_outside_untouched()


def test_a_hidden_file_of_a_tool_folder_is_empty_at_the_name_the_folder_is_shown_at(
    host: _Host,
) -> None:
    """The folder is bound from its real path at another name, where the file is masked."""
    (host.real / "key").write_text("key\n", encoding="utf-8")
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(f"wc -c < {host.shown}/key; cat {host.shown}/file"),
            extra_ro_paths=(),
            tool_paths=(host.shown,),
            grant_sources=((host.shown, host.real),),
            hide_paths=(host.real / "key",),
        )
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "0\nreal\n", ""), done


def _device(host: _Host) -> kinds.JailPolicy:
    """Return a policy with a device whose mount point lies in a tool folder bound from `held`."""
    if not _PTMX.is_char_device():
        pytest.skip(f"{_PTMX} is no device here")
    return dataclasses.replace(
        host.policy(),
        extra_ro_paths=(),
        tool_paths=(_PTMX.parent,),
        grant_sources=((_PTMX.parent, host.held),),
        extra_device_paths=(_PTMX,),
    )


def test_a_device_behind_a_link_fails_the_start_and_leaves_the_file_there(host: _Host) -> None:
    """The launcher opened the mount point for writing, which emptied the file the link led to."""
    (host.held / "ptmx").symlink_to(host.outside / "file")
    remedy = "Name the device the link leads to."
    said = f"extra_device path {_PTMX}: {_LINK}, {_NO_MOUNT} {remedy}"
    assert _refusal(host, _device(host)) == said
    host.assert_outside_untouched()


def test_a_device_over_a_folder_is_refused_as_before(host: _Host) -> None:
    """The words are those of the file that the launcher cannot make there."""
    (host.held / "ptmx").mkdir()
    assert _refusal(host, _device(host)) == "Is a directory (os error 21)"


@pytest.mark.parametrize("end", ["", "in", "absent"], ids=["at-the-link", "present", "absent"])
@pytest.mark.parametrize("kind", ["read grant", "tool folder"])
def test_a_read_grant_or_tool_folder_behind_a_link_is_left_out(
    host: _Host, kind: str, end: str
) -> None:
    """The link stays as the earlier mount shows it, and nothing is made where it leads.

    An absent end was made on the host, and the mount went there.
    """
    (host.held / "link").symlink_to(host.outside / "folder")
    link = host.shown / "link"
    names = (host.shown, link / end)
    script = f"readlink {link}; cat {link / end}/file 2>/dev/null; echo started"
    started = jail.run_in_jail(
        dataclasses.replace(
            host.policy(script),
            extra_ro_paths=names if kind == "read grant" else (),
            tool_paths=names if kind == "tool folder" else (),
            grant_sources=((host.shown, host.held), (link / end, host.real)),
        )
    )
    said = f"{host.outside / 'folder'}\nstarted\n"
    assert (started.returncode, started.stdout, started.stderr) == (0, said, ""), started
    host.assert_outside_untouched()


@pytest.mark.parametrize("kind", ["read grant", "tool folder"])
def test_a_bind_that_is_left_out_for_a_link_has_no_masks_of_its_own(host: _Host, kind: str) -> None:
    """The start failed: a mask was due where the bind would have shown the hidden folder."""
    (host.real / "secret").mkdir()
    (host.held / "link").symlink_to(host.outside / "folder")
    link = host.shown / "link"
    names = (host.shown, link)
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(f"readlink {link}; echo started"),
            extra_ro_paths=names if kind == "read grant" else (),
            tool_paths=names if kind == "tool folder" else (),
            grant_sources=((host.shown, host.held), (link, host.real)),
            hide_paths=(host.real / "secret",),
        )
    )
    said = f"{host.outside / 'folder'}\nstarted\n"
    assert (done.returncode, done.stdout, done.stderr) == (0, said, ""), done
    host.assert_outside_untouched()


def test_an_absent_mount_point_is_made(host: _Host) -> None:
    """Each folder above it is made too, in the jail's own root and in the workspace."""
    far, near = host.base / "a/b/file", host.workspace / "c/d"
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(f"cat {far} {near}/file; echo more > {near}/made; ls {host.base}/a"),
            extra_ro_paths=(far,),
            extra_rw_paths=(near,),
            grant_sources=((far, host.real / "file"), (near, host.real)),
        )
    )
    assert (done.returncode, done.stdout) == (0, "real\nreal\nb\n"), done
    assert (host.real / "made").read_text(encoding="utf-8") == "more\n"
    assert not (host.base / "a").exists()
    assert (host.workspace / "c/d").is_dir()


def test_a_tool_folder_that_is_a_file_is_left_out(host: _Host) -> None:
    """The start works, and the file is not in the jail."""
    tool = host.real / "file"
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(f"cat {tool} 2>/dev/null || echo left out"), tool_paths=(tool,)
        )
    )
    assert (done.returncode, done.stdout) == (0, "left out\n"), done


def test_a_grant_in_a_hidden_folder_keeps_its_writes_once_the_mask_is_sealed(host: _Host) -> None:
    """The seal is on the mask's own mount: whole, it would make the grant read-only too."""
    hidden = host.workspace / "hidden"
    (hidden / "open").mkdir(parents=True)
    (hidden / "key").write_text("key\n", encoding="utf-8")
    script = (
        "ls hidden; echo made > hidden/open/made && echo written; "
        "{ echo x > hidden/new; } 2>/dev/null || echo refused; "
        "mkdir hidden/folder 2>/dev/null || echo refused"
    )
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(script), hide_paths=(hidden,), extra_rw_paths=(hidden / "open",)
        )
    )
    assert (done.returncode, done.stdout) == (0, "open\nwritten\nrefused\nrefused\n"), done
    assert (hidden / "open/made").read_text(encoding="utf-8") == "made\n"
    assert sorted(p.name for p in hidden.iterdir()) == ["key", "open"]


def test_a_grant_in_a_hidden_folder_that_no_mount_shows_works(disk: pathlib.Path) -> None:
    """The jail holds the way to the grant and no more of the folder, and no command adds to it."""
    host = _made(disk)
    (host.real / "open").mkdir()
    script = (
        f"ls -A {host.real}; echo made > {host.real}/open/made && echo written; "
        f"{{ echo x > {host.real}/new; }} 2>/dev/null || echo refused"
    )
    done = jail.run_in_jail(
        dataclasses.replace(
            host.policy(script), hide_paths=(host.real,), extra_rw_paths=(host.real / "open",)
        )
    )
    assert (done.returncode, done.stdout) == (0, "open\nwritten\nrefused\n"), done
    assert (host.real / "open/made").read_text(encoding="utf-8") == "made\n"
    assert sorted(p.name for p in host.real.iterdir()) == ["file", "open"]


def test_a_command_gets_no_handle_of_a_mount_point(host: _Host) -> None:
    """A handle of a mount would lead a command to it past the names of the jail."""
    hidden = host.workspace / "hidden"
    hidden.mkdir()
    done = jail.run_in_jail(
        dataclasses.replace(host.policy("ls /proc/self/fd"), hide_paths=(hidden,))
    )
    # Its three streams, and the folder that `ls` has open.
    assert done.returncode == 0 and set(done.stdout.split()) <= set("0123"), done


def test_a_mount_point_of_another_kind_or_in_a_read_only_grant_is_refused_as_before(
    host: _Host,
) -> None:
    """The words are the system's for a folder or a file that cannot be made or mounted on."""
    (host.held / "file").write_text("held\n", encoding="utf-8")
    (host.held / "folder").mkdir()
    ops, policy = host.workspace / "ops", host.policy()
    (ops / "file").mkdir(parents=True)
    (ops / "folder").write_text("", encoding="utf-8")
    (ops / "absent").write_text("", encoding="utf-8")

    def granted(name: str, *, write: bool) -> str:
        grant = host.shown / name
        said = _refusal(
            host,
            dataclasses.replace(
                policy,
                extra_ro_paths=(host.shown,) if write else (host.shown, grant),
                extra_rw_paths=(grant,) if write else (),
                grant_sources=(*policy.grant_sources, (grant, host.real)),
            ),
        )
        named = f"{'write' if write else 'read'} grant {grant} (bound from {host.real}): "
        assert said.startswith(named), said
        return said.removeprefix(named)

    def protected(name: str) -> str:
        return _refusal(
            host,
            dataclasses.replace(
                policy,
                extra_ro_paths=(ops,),
                grant_sources=((ops, host.held),),
                extra_protect_paths=(ops / name,),
            ),
        )

    for write in (False, True):
        assert granted("file", write=write) == "bind: ENOTDIR: Not a directory"
        for name in ("absent", "absent/deep"):
            said = granted(name, write=write)
            assert said == "mount point: Read-only file system (os error 30)"
        assert granted("file/a", write=write) == "mount point: File exists (os error 17)"
        assert granted("file/a/b", write=write) == "mount point: Not a directory (os error 20)"
    # Here a folder is protected where the grant shows a file, then a file where it shows a folder.
    assert protected("file") == "File exists (os error 17)"
    said = protected("folder")
    assert said.startswith(f"protect bind {ops / 'folder'} -> /tmp/agent6-jail-root-")
    assert said.endswith(f"/root{ops / 'folder'}: ENOTDIR: Not a directory")
    assert protected("absent") == "Read-only file system (os error 30)"
    workspace = dataclasses.replace(
        policy,
        extra_ro_paths=(host.workspace.parent,),
        grant_sources=((host.workspace.parent, host.held),),
    )
    (host.held / "ws").write_text("", encoding="utf-8")
    assert _refusal(host, workspace) == "File exists (os error 17)"


def test_mount_points_inside_a_nested_mount_of_a_grant_work(host: _Host) -> None:
    """A grant, a protected path and a mask go onto folders and files of a mount in the tree."""
    if shutil.which("unshare") is None:
        pytest.skip("needs unshare to nest a mount under a grant")
    for folder in (host.held / "nested", host.workspace / "nested"):
        folder.mkdir()
    inner = textwrap.dedent(
        """
        import ctypes, pathlib, sys
        from agent6 import kinds
        from agent6.sandbox import jail

        libc = ctypes.CDLL(None, use_errno=True)
        workspace, held, real = map(pathlib.Path, sys.argv[1:4])
        for tree in (workspace, held):
            nested = tree / "nested"
            if libc.mount(b"tmpfs", str(nested).encode(), b"tmpfs", 0, None) != 0:
                print("MOUNT_FAILED", ctypes.get_errno())
                raise SystemExit(0)
            (nested / "folder").mkdir()
            for name in ("key", "spec"):
                (nested / name).write_text(name)
        script = (
            "cat $1/nested/folder/file $2/nested/folder/file; wc -c < $1/nested/key;"
            " { echo x > nested/spec; } 2>/dev/null || cat nested/spec; echo;"
            " echo x > nested/key 2>/dev/null || wc -c < nested/key"
        )
        done = jail.run_in_jail(
            kinds.JailPolicy(
                cwd=workspace,
                argv=("sh", "-c", script, "sh", str(held), str(workspace)),
                isolation="full",
                extra_ro_paths=(held, held / "nested/folder", workspace / "nested/folder"),
                grant_sources=(
                    (held / "nested/folder", real),
                    (workspace / "nested/folder", real),
                ),
                extra_protect_paths=(workspace / "nested/spec",),
                hide_paths=(held / "nested/key", workspace / "nested/key"),
                timeout_s=20.0,
            )
        )
        print(done.stdout.split(), done.returncode)
        """
    )
    argv = ["unshare", "--map-root-user", "--mount", "--propagation", "private", sys.executable]
    argv += ["-c", inner, *map(str, (host.workspace, host.held, host.real))]
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if "MOUNT_FAILED" in proc.stdout or proc.stderr.startswith("unshare:"):
        pytest.skip(f"could not nest a mount: {proc.stdout[:200]} {proc.stderr[:200]}")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "['real', 'real', '0', 'spec', '0'] 0\n", proc
