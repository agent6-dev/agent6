# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a jailed command must not be able to do to the host."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import pytest

from agent6 import kinds

pytestmark = pytest.mark.needs_namespaces


@pytest.mark.parametrize("level", ["partial", "full"])
def test_a_jailed_command_cannot_create_a_device_node(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """A jailed command cannot mknod a block device for the host disk.

    Under `sudo agent6` on a profile with no user namespace the child holds real CAP_MKNOD
    and no MS_NODEV bind, so such a node in its own workspace would read and write raw
    sectors past every path. Denied by the seccomp rule, which refuses mknod/mknodat by
    device type, and by Landlock, which grants MakeChar/MakeBlock nowhere; this pin cannot
    tell the two apart.
    """
    from agent6.config import model as config_model
    from agent6.sandbox import jail
    from agent6.tools import policy

    res = jail.run_in_jail(
        policy.jail_policy(
            tmp_path,
            config_model.Config(),
            level,
            ("sh", "-c", "mknod disk b 8 0; mknod tty c 5 0; ls disk tty 2>&1"),
            network="none",
        )
    )
    assert "No such file" in res.stdout or "cannot access" in res.stdout
    assert not (tmp_path / "disk").exists() and not (tmp_path / "tty").exists()


def test_a_fifo_is_still_a_thing_a_build_can_make(tmp_path: pathlib.Path) -> None:
    """Device nodes are blocked by mode, not by denying mknodat: a fifo still works.

    `mkfifo` and socket nodes go through mknodat too, and builds use them. `full` only: on
    `partial` with protect_git no new top-level entry in cwd can be created at all (the
    carve-out grants RW on cwd's existing children, never cwd itself), so a fifo there fails
    for an unrelated reason.
    """
    level = "full"
    from agent6.config import model as config_model
    from agent6.sandbox import jail
    from agent6.tools import policy

    res = jail.run_in_jail(
        policy.jail_policy(
            tmp_path,
            config_model.Config(),
            level,
            ("sh", "-c", f"mkfifo {level}.pipe && test -p {level}.pipe && echo fifo-ok"),
            network="none",
        )
    )
    assert "fifo-ok" in res.stdout, res.stdout + res.stderr


def test_every_mount_carries_the_nosuid_nodev_floor(tmp_path: pathlib.Path) -> None:
    """Every mount in the jail's own mountinfo carries the nosuid/nodev/noexec floor.

    Enumerating what is mounted closes the class; a list of remembered paths misses the
    next one. The /dev nodes are the one exception, by necessity: a device node mounted
    nodev is unusable, so they carry nosuid and noexec only. A bind inherits its source
    mount's flags, so on a host whose /tmp is already nosuid this cannot distinguish an
    explicit floor from an inherited one; the launcher sets the flags explicitly for that
    reason (probed on ext4, the tool_paths mount came back `ro,relatime` without them).
    """
    from agent6 import kinds
    from agent6.sandbox import jail

    probe = (
        "for l in open('/proc/self/mountinfo'):\n"
        "    f = l.split(' - ')[0].split()\n"
        "    print(f[4], f[5])\n"
    )
    # WITH the operator grants: a bare policy mounts none of them, and checking
    # only what a bare policy mounts is how tool_paths and extra_ro_paths kept
    # their gap through the sweep that was meant to close this class.
    tool_dir, ro_dir = tmp_path / "tools", tmp_path / "ro"
    tool_dir.mkdir()
    ro_dir.mkdir()
    (ro_dir / "f.txt").write_text("x", encoding="utf-8")
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path,
            argv=("python3", "-c", probe),
            isolation="full",
            tool_paths=(tool_dir,),
            extra_ro_paths=(ro_dir,),
            timeout_s=20.0,
        )
    )
    rows = [ln.split() for ln in (res.stdout or "").strip().splitlines() if ln.split()]
    if not rows:
        pytest.skip(f"probe did not run: {res.stderr[:200]}")

    for mountpoint, flags in rows:
        assert "nosuid" in flags, f"{mountpoint} lacks nosuid: {flags}"
        if mountpoint.startswith("/dev/"):
            continue  # a device node mounted nodev cannot be used as one
        assert "nodev" in flags, f"{mountpoint} lacks nodev: {flags}"


def test_a_submount_inside_a_grant_carries_the_floor_too(tmp_path: pathlib.Path) -> None:
    """The floor reaches the submounts a recursive bind carries in, not just each grant's top.

    `MS_REC` is silently ignored on `MS_REMOUNT`; recursive attribute changes need
    `mount_setattr(AT_RECURSIVE)`. Otherwise a mount nested inside a grant arrives with its
    source flags: a tmpfs under a read-only grant comes in `rw,relatime`, and a jailed command
    writes a file that is still on the host afterwards. The sibling mountinfo test cannot
    catch this on a host with no nested mount under any grant. Creating the submount needs a
    mount namespace, so the probe runs under `unshare`; the jail's own userns nests inside it.
    """
    import shutil
    import subprocess
    import sys
    import textwrap

    if shutil.which("unshare") is None:
        pytest.skip("needs unshare to nest a mount under a grant")

    ws, ro, tools = (tmp_path / n for n in ("ws", "ro", "tools"))
    for d in (ws, ws / "vendor", ro / "sub", tools / "sub"):
        d.mkdir(parents=True)

    inner = textwrap.dedent(
        """
        import ctypes, sys
        from pathlib import Path
        from agent6.sandbox.jail import run_in_jail
        from agent6.kinds import JailPolicy

        libc = ctypes.CDLL(None, use_errno=True)
        ws, ro, tools = (Path(p) for p in sys.argv[1:4])
        alias = ro.parent / "hidden" / "alias"
        alias.parent.mkdir()
        alias.symlink_to(ro)
        for sub in (ws / "vendor", ro / "sub", tools / "sub"):
            if libc.mount(b"tmpfs", str(sub).encode(), b"tmpfs", 0, None) != 0:
                print("MOUNT_FAILED", ctypes.get_errno())
                raise SystemExit(0)

        probe = (
            "import os, sys\\n"
            "flags = os.statvfs(sys.argv[1]).f_flag\\n"
            "floor = os.ST_RDONLY | os.ST_NOSUID | os.ST_NODEV\\n"
            "print('rebound', flags & floor == floor)\\n"
            "for l in open('/proc/self/mountinfo'):\\n"
            "    f = l.split(' - ')[0].split()\\n"
            "    print(f[4], f[5])\\n"
        )
        res = run_in_jail(
            JailPolicy(
                cwd=ws,
                argv=("python3", "-c", probe, str(alias / "sub")),
                isolation="full",
                tool_paths=(tools,),
                extra_ro_paths=(ro, alias),
                grant_sources=((alias, ro),),
                hide_paths=(alias.parent,),
                timeout_s=20.0,
            )
        )
        print(res.stdout)
        print("STDERR", res.stderr[:300])
        """
    )
    proc = subprocess.run(
        [
            "unshare",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",  # the unshare(1) flag value, not our network vocabulary
            sys.executable,
            "-c",
            inner,
            str(ws),
            str(ro),
            str(tools),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    if "MOUNT_FAILED" in out or proc.stderr.startswith("unshare:"):
        pytest.skip(f"could not nest a mount: {out[:200]} {proc.stderr[:200]}")
    assert proc.returncode == 0, proc.stderr
    assert "rebound True" in out, out
    rows = [ln.split() for ln in out.strip().splitlines() if ln.startswith("/")]
    if not rows:
        pytest.skip(f"probe did not run: {out[:200]} {proc.stderr[:300]}")

    nested = [(mp, fl) for mp, fl in rows if mp.endswith(("/vendor", "/ro/sub", "/tools/sub"))]
    assert len(nested) == 3, f"the submounts did not reach the jail: {rows}"
    for mountpoint, flags in nested:
        assert "nosuid" in flags and "nodev" in flags, f"{mountpoint} lacks the floor: {flags}"
        # Under a read-only grant the submount must be read-only as well: the
        # grant is what the operator made read-only, not its top mount.
        if "/ro/" in mountpoint or "/tools/" in mountpoint:
            assert flags.startswith("ro"), f"{mountpoint} is writable inside a RO grant: {flags}"


def test_a_mount_moved_under_a_read_grant_during_the_launch_is_read_only(
    tmp_path: pathlib.Path,
) -> None:
    """A mount renamed under a read grant's source while the root is built arrives read-only.

    The launcher listed the mounts once, before it built the root, and floored only those
    under each grant's source. A directory renamed into the source afterwards carried its
    nested mount in writable, the only filesystem boundary on a kernel without Landlock.
    strace holds the launcher in its one symlink call (`/dev/ptmx`), after that listing and
    before the grant binds, while the test renames the directory.
    """
    import shutil
    import subprocess
    import sys
    import textwrap

    trace = shutil.which("strace")
    if shutil.which("unshare") is None or trace is None:
        pytest.skip("needs unshare and strace to move a mount during a launch")

    ws, grant, away = (tmp_path / n for n in ("ws", "grant", "away"))
    for d in (ws, grant, away / "moved" / "sub"):
        d.mkdir(parents=True)

    inner = textwrap.dedent(
        """
        import ctypes, json, subprocess, sys, time
        from pathlib import Path
        from agent6.kinds import JailPolicy
        from agent6.sandbox import jail_launcher

        libc = ctypes.CDLL(None, use_errno=True)
        trace = sys.argv[1]
        ws, grant, away = (Path(p) for p in sys.argv[2:5])
        if libc.mount(b"tmpfs", str(away / "moved" / "sub").encode(), b"tmpfs", 0, None) != 0:
            print("MOUNT_FAILED", ctypes.get_errno())
            raise SystemExit(0)
        probe = (
            "import os, sys\\n"
            "flags = os.statvfs(sys.argv[1]).f_flag\\n"
            "open(sys.argv[2], 'w').write(str(flags & os.ST_RDONLY == os.ST_RDONLY))\\n"
        )
        policy = JailPolicy(
            cwd=ws,
            argv=("python3", "-c", probe, str(grant / "moved" / "sub"), str(ws / "read-only")),
            isolation="full",
            extra_ro_paths=(grant,),
            timeout_s=20.0,
        )
        hold = "inject=symlinkat,?symlink:delay_exit=3000000"
        argv = [trace, "-f", "-qq", "-o", "/dev/null", "-e", "trace=symlinkat,?symlink"]
        argv += ["-e", hold, str(jail_launcher.require_jail_binary())]
        launcher = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        launcher.stdin.write(json.dumps(jail_launcher.policy_spec(policy)))
        launcher.stdin.close()
        time.sleep(1.5)
        (away / "moved").rename(grant / "moved")
        out, err = launcher.communicate(timeout=60)
        result = ws / "read-only"
        print("RESULT", result.read_text() if result.exists() else "none")
        print("STDOUT", out[:300])
        print("STDERR", err[:300])
        """
    )
    proc = subprocess.run(
        [
            "unshare",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",  # the unshare(1) flag value, not our network vocabulary
            sys.executable,
            "-c",
            inner,
            trace,
            str(ws),
            str(grant),
            str(away),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    if "MOUNT_FAILED" in out or proc.stderr.startswith("unshare:"):
        pytest.skip(f"could not nest a mount: {out[:200]} {proc.stderr[:200]}")
    if "ptrace" in out and "Operation not permitted" in out:
        pytest.skip("tracing unavailable")
    assert proc.returncode == 0, proc.stderr
    assert "RESULT True" in out, out


def test_a_protect_path_with_its_own_submount_still_jails(tmp_path: pathlib.Path) -> None:
    """A mount nested under a protect path stays visible and read-only under the protect bind.

    `.git/objects` on its own bind is carried in by the recursive workspace bind and then
    covered by the protect bind; remounting its stale mountinfo line, which is not a mount
    point any more, is EINVAL and would refuse every jailed command.
    """
    import shutil
    import subprocess
    import sys
    import textwrap

    if shutil.which("unshare") is None:
        pytest.skip("needs unshare to nest a mount under a protect path")

    ws = tmp_path / "ws"
    (ws / ".git" / "objects").mkdir(parents=True)

    probe = (
        "echo run-ok; "
        "cat .git/objects/seed; "
        "{ echo x > .git/objects/tamper; } 2>/dev/null"
        " && echo OBJECTS-WRITABLE || echo objects-protected; "
        "{ echo x > .git/tamper; } 2>/dev/null"
        " && echo GIT-WRITABLE || echo git-protected; "
        "echo w > note.txt && echo ws-writable"
    )
    inner = textwrap.dedent(
        f"""
        import ctypes, sys
        from pathlib import Path
        from agent6.sandbox.jail import run_in_jail
        from agent6.kinds import JailPolicy

        libc = ctypes.CDLL(None, use_errno=True)
        ws = Path(sys.argv[1])
        sub = ws / ".git" / "objects"
        if libc.mount(b"tmpfs", str(sub).encode(), b"tmpfs", 0, None) != 0:
            print("MOUNT_FAILED", ctypes.get_errno())
            raise SystemExit(0)
        (sub / "seed").write_text("seeded-content")
        try:
            res = run_in_jail(
                JailPolicy(
                    cwd=ws,
                    argv=("sh", "-c", {probe!r}),
                    isolation="full",
                    extra_protect_paths=(ws / ".git",),
                    timeout_s=20.0,
                )
            )
        except Exception as exc:
            print("JAIL-REFUSED:", exc)
        else:
            print(res.stdout)
            print("STDERR", res.stderr[:300])
        """
    )
    proc = subprocess.run(
        [
            "unshare",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",  # the unshare(1) flag value, not our network vocabulary
            sys.executable,
            "-c",
            inner,
            str(ws),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    if "MOUNT_FAILED" in out or proc.returncode != 0:
        pytest.skip(f"could not nest a mount: {out[:200]} {proc.stderr[:200]}")
    assert "run-ok" in out, f"the jail refused outright: {out[:400]}"
    assert "seeded-content" in out, f"the nested mount's content is hidden: {out[:400]}"
    assert "objects-protected" in out and "OBJECTS-WRITABLE" not in out, out[:400]
    assert "git-protected" in out and "GIT-WRITABLE" not in out, out[:400]
    assert "ws-writable" in out, out[:400]


def test_a_locked_flag_on_a_system_bind_source_is_carried_not_cleared(
    tmp_path: pathlib.Path,
) -> None:
    """A system bind whose source carries a locked flag is remounted read-only with those flags.

    /etc/alternatives on a noexec tmpfs is a hardened host's shape; clearing a locked flag
    in a user namespace is refused EPERM, so the jail would fail closed on exactly the hosts
    hardened the way its own floor recommends.
    """
    import shutil
    import subprocess
    import sys
    import textwrap

    if shutil.which("unshare") is None:
        pytest.skip("needs unshare to overmount a system bind source")
    if not pathlib.Path("/etc/alternatives").is_dir():
        pytest.skip("no /etc/alternatives on this host")

    ws = tmp_path / "ws"
    ws.mkdir()

    inner = textwrap.dedent(
        """
        import ctypes, sys
        from pathlib import Path
        from agent6.sandbox.jail import run_in_jail
        from agent6.kinds import JailPolicy

        MS_NOSUID, MS_NODEV, MS_NOEXEC = 2, 4, 8
        libc = ctypes.CDLL(None, use_errno=True)
        flags = MS_NOSUID | MS_NODEV | MS_NOEXEC
        if libc.mount(b"tmpfs", b"/etc/alternatives", b"tmpfs", flags, None) != 0:
            print("MOUNT_FAILED", ctypes.get_errno())
            raise SystemExit(0)
        try:
            res = run_in_jail(
                JailPolicy(
                    cwd=Path(sys.argv[1]),
                    argv=("sh", "-c", "echo probe-ok"),
                    isolation="full",
                    timeout_s=20.0,
                )
            )
        except Exception as exc:
            print("JAIL-REFUSED:", exc)
        else:
            print(res.stdout)
            print("STDERR", res.stderr[:300])
        """
    )
    proc = subprocess.run(
        [
            "unshare",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",  # the unshare(1) flag value, not our network vocabulary
            sys.executable,
            "-c",
            inner,
            str(ws),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    if "MOUNT_FAILED" in out or proc.returncode != 0:
        pytest.skip(f"could not overmount: {out[:200]} {proc.stderr[:200]}")
    assert "probe-ok" in out, f"the jail refused on a hardened system mount: {out[:400]}"


def test_the_teardown_call_is_denied_and_pipe_is_not(tmp_path: pathlib.Path) -> None:
    """umount2 is denied and syscall 22 (`pipe(2)` on x86_64) is left alone.

    The 64-bit table has no legacy umount; number 22 is the i386 table's, unreachable either
    way since seccompiler's arch prologue kills a foreign-arch caller. A probe that read
    22's success as "legacy umount allowed" would deny pipe(2) under a comment about
    unmounting, unnoticed because glibc routes pipe() through pipe2(). Both halves matter:
    the jail denies the teardown and leaves an ordinary syscall alone.
    """
    import platform

    from agent6 import kinds
    from agent6.sandbox import jail

    # Numbers, not names: the point is which number the arch assigns to what.
    by_arch = {"x86_64": (166, 22), "aarch64": (39, None)}  # (umount2, pipe or none)
    if platform.machine() not in by_arch:
        pytest.skip(f"no syscall numbers pinned for {platform.machine()}")
    umount2_nr, pipe_nr = by_arch[platform.machine()]

    probe = (
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "buf = (ctypes.c_int * 2)()\n"
        f"print('umount2', libc.syscall(ctypes.c_long({umount2_nr}), b'/proc', 0),"
        " ctypes.get_errno())\n"
        + (
            f"print('pipe', libc.syscall(ctypes.c_long({pipe_nr}), ctypes.byref(buf)),"
            " ctypes.get_errno())\n"
            if pipe_nr
            else ""
        )
    )
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path, argv=("python3", "-c", probe), isolation="full", timeout_s=20.0
        )
    )
    out = res.stdout or ""
    if "umount2" not in out:
        pytest.skip(f"probe did not run: {res.stderr[:200]}")
    umount2_line = next(ln for ln in out.splitlines() if ln.startswith("umount2"))
    assert umount2_line.split()[1] == "-1", f"the unmount call reached the jail: {umount2_line}"
    assert umount2_line.split()[2] == "1", f"denied by something other than the filter: {out}"
    if pipe_nr:
        pipe_line = next(ln for ln in out.splitlines() if ln.startswith("pipe"))
        assert pipe_line.split()[1] == "0", f"the jail denies pipe(2): {pipe_line}"


def test_the_jail_launcher_does_not_carry_the_agent_env_into_the_jail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A jailed command cannot read the operator's provider key.

    Under `full` the launcher is PID 1 inside the jail, so its environment is at
    `/proc/1/environ`. docs/security.md says secrets never reach the jail: the launcher reads
    nothing from its environment (the policy arrives on stdin), so it gets none.
    """
    from agent6 import kinds
    from agent6.sandbox import jail

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-CANARY-must-not-leak")
    probe = (
        "import glob\n"
        "for p in sorted(glob.glob('/proc/[0-9]*/environ')):\n"
        "    try: d = open(p, 'rb').read()\n"
        "    except Exception: continue\n"
        "    if b'CANARY' in d: print('LEAK ' + p)\n"
    )
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path, argv=("python3", "-c", probe), isolation="full", timeout_s=20.0
        )
    )
    assert "LEAK" not in (res.stdout or ""), f"the agent's env reached the jail: {res.stdout}"


def test_a_fully_populated_policy_holds_every_invariant(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every jail invariant at once, against a policy with every field set.

    The tests around this one each exercise a default-shaped policy, which mounts neither
    tool_paths nor extra_ro_paths, so enumerating "every mount" there misses them. This one
    populates the whole surface (ro/rw/protect grants, tool paths, a child env, a memory
    cap) and asserts the properties together. Limit on the gaps half: a bind inherits its
    source mount's flags, and pytest's tmp_path is usually on a tmpfs already carrying
    nosuid,nodev, so on such a host this cannot tell an explicit floor from an inherited one;
    it bites where tmp is ext4. The leak and protect halves are deterministic everywhere.
    """
    from agent6 import kinds
    from agent6.sandbox import jail

    ws, ro, rw, tools = (tmp_path / n for n in ("ws", "ro", "rw", "tools"))
    for d in (ws, ro, rw, tools):
        d.mkdir()
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (ro / "f.txt").write_text("ro", encoding="utf-8")
    monkeypatch.setenv("AGENT_ONLY_CANARY", "sk-PARENT-SECRET")

    probe = (
        "import os, glob\n"
        "me = os.getpid()\n"
        "gaps = []\n"
        "for l in open('/proc/self/mountinfo'):\n"
        "    f = l.split(' - ')[0].split()\n"
        "    if f[4].startswith('/dev/'): continue\n"
        "    if 'nosuid' not in f[5] or 'nodev' not in f[5]: gaps.append(f[4])\n"
        "print('GAPS', gaps)\n"
        "def env(p):\n"
        # Denied beats readable-and-empty: PID 1 is non-dumpable and the child
        # holds no capability, so its /proc entry cannot be opened at all.
        "    try: return open(p,'rb').read()\n"
        "    except OSError: return b''\n"
        "leak = [p for p in glob.glob('/proc/[0-9]*/environ')\n"
        "        if int(p.split('/')[2]) != me and b'PARENT-SECRET' in env(p)]\n"
        "print('LEAK', leak)\n"
        "try:\n"
        "    open('.git/config','w').write('x'); print('PROTECT writable')\n"
        "except OSError: print('PROTECT refused')\n"
    )
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=ws,
            argv=("python3", "-c", probe),
            isolation="full",
            env=(("CHILD_VAR", "child-only"),),
            extra_ro_paths=(ro,),
            extra_rw_paths=(rw,),
            extra_protect_paths=(ws / ".git",),
            tool_paths=(tools,),
            timeout_s=30.0,
            memory_limit_mib=512,
        )
    )
    out = res.stdout or ""
    if "GAPS" not in out:
        pytest.skip(f"probe did not run: {res.stderr[:200]}")
    assert "GAPS []" in out, f"a mount in a fully-populated policy lacks the floor: {out}"
    assert "LEAK []" in out, f"the agent's environment reached the jail: {out}"
    assert "PROTECT refused" in out, f"a protect path was writable: {out}"


# One `full` launch in a mount namespace whose /tmp is a fresh tmpfs holding one regular file,
# /tmp/agent6-jail-root-<uid>. The workspace is /tmp, as in the trial launch that decides `auto`.
# Prints the launch and what it left in /tmp.
_LAUNCH_IN_A_TAKEN_TMP = """
import ctypes, json, os, pathlib, sys

uid, gid = os.getuid(), os.getgid()
try:
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNS)
    pathlib.Path("/proc/self/setgroups").write_text("deny")
    pathlib.Path("/proc/self/uid_map").write_text(f"{uid} {uid} 1")
    pathlib.Path("/proc/self/gid_map").write_text(f"{gid} {gid} 1")
    if ctypes.CDLL(None, use_errno=True).mount(b"tmpfs", b"/tmp", b"tmpfs", 0, None):
        raise OSError(ctypes.get_errno(), "mount")
except OSError as exc:
    sys.exit(f"no private /tmp: {exc}")
pathlib.Path(f"/tmp/agent6-jail-root-{uid}").touch()

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher

mounts_under_tmp = (
    "while read -r _ _ _ _ at _; do case $at in /tmp/*) echo mounted $at;; esac; done"
    " < /proc/self/mountinfo"
)
try:
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=pathlib.Path("/tmp"),
            argv=("sh", "-c", "ls -A /tmp; " + mounts_under_tmp),
            isolation="full",
            extra_rw_paths=tuple(map(pathlib.Path, sys.argv[1:])),
            timeout_s=20.0,
        )
    )
    report = {"returncode": res.returncode, "stdout": res.stdout, "stderr": res.stderr}
except jail_launcher.JailUnavailableError as exc:
    report = {"refused": str(exc)}
print(json.dumps(report | {"left": sorted(os.listdir("/tmp"))}))
"""


def _launch_in_a_taken_tmp(*write_grants: str) -> dict[str, Any]:
    import json
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", _LAUNCH_IN_A_TAKEN_TMP, *write_grants],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.stderr.startswith("no private /tmp"):
        pytest.skip(proc.stderr.strip())
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_a_full_launch_needs_no_fixed_name_in_tmp() -> None:
    """A `full` launch runs with /tmp/agent6-jail-root-<uid> taken by a file.

    Regression: the root was mounted on that fixed name. Another local user who created it
    first failed the `full` trial launch, and `auto` ran at `partial`. The launch also leaves
    /tmp as it found it, and a workspace that contains /tmp shows no copy of the root.
    """
    taken = f"agent6-jail-root-{os.getuid()}"
    report = _launch_in_a_taken_tmp()
    assert report.get("returncode") == 0, report
    assert report["stdout"] == f"{taken}\n", report
    assert report["left"] == [taken]


def test_a_failed_full_launch_leaves_no_directory_in_tmp() -> None:
    """A `full` launch that fails while building its root leaves no directory in /tmp.

    A refused grant stops the build after the root and its system binds are mounted.
    """
    report = _launch_in_a_taken_tmp("/dev")
    assert "/dev cannot be granted" in report["refused"], report
    assert report["left"] == [f"agent6-jail-root-{os.getuid()}"]


@pytest.mark.needs_namespaces
def test_launchers_starting_at_once_do_not_wipe_each_others_root(tmp_path: pathlib.Path) -> None:
    """Two launchers starting together on one uid both come up, each in its own mount namespace.

    Each launcher builds its root in a fresh directory of its own and in its own mount
    namespace, so neither can remove the tree the other is building. Reachable from /parallel
    children (separate agent6 processes, one uid) and from any command run while an MCP
    server's launcher is alive. Asserted with real concurrency, and on the mount namespaces:
    a per-child namespace keeps one child's grants out of another's view.
    """
    import threading

    from agent6 import kinds
    from agent6.sandbox import jail

    probe = (
        "import os, time\nprint(os.readlink('/proc/self/ns/mnt'), flush=True)\ntime.sleep(1.5)\n"
    )
    results: dict[int, str] = {}
    failures: dict[int, str] = {}

    def one(i: int) -> None:
        try:
            res = jail.run_in_jail(
                kinds.JailPolicy(
                    cwd=tmp_path,
                    argv=("/usr/bin/python3", "-c", probe),
                    isolation="full",
                    timeout_s=30.0,
                )
            )
            results[i] = res.stdout.strip() or f"rc={res.returncode} {res.stderr.strip()[:60]}"
        except Exception as exc:
            failures[i] = f"{type(exc).__name__}: {exc}"

    threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not failures, f"concurrent launchers collided: {failures}"
    namespaces = [v for v in results.values() if v.startswith("mnt:")]
    assert len(namespaces) == 4, results
    assert len(set(namespaces)) == 4, f"children shared a mount namespace: {namespaces}"


def test_dev_shm_is_the_jails_own_and_writable(tmp_path: pathlib.Path) -> None:
    """/dev/shm is mounted and granted, as the jail's own tmpfs.

    POSIX shared memory is ordinary for real toolchains (a headless chromium aborts without
    it); a mount without a grant does nothing. What a command writes there is invisible to
    the host and gone when the jail exits.
    """
    from agent6.config import model as config_model
    from agent6.sandbox import jail
    from agent6.tools import policy

    marker = "agent6-shm-probe"
    res = jail.run_in_jail(
        policy.jail_policy(
            tmp_path,
            config_model.Config(),
            "full",
            (
                "sh",
                "-c",
                f"stat -f -c %T /dev/shm && echo x > /dev/shm/{marker} && ls /dev/shm",
            ),
            network="none",
        )
    )
    assert res.returncode == 0, res.stderr[-400:]
    assert "tmpfs" in res.stdout, res.stdout
    assert marker in res.stdout, res.stdout
    assert not pathlib.Path(f"/dev/shm/{marker}").exists(), "the jail wrote the HOST's /dev/shm"


@pytest.mark.parametrize("level", ["partial", "full"])
def test_pidfd_getfd_is_denied_and_pidfd_open_is_not(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """pidfd_getfd is EPERM at both levels; pidfd_open, the harmless handle, is not denied.

    pidfd_getfd steals an open fd out of another process's table, gated only by
    ptrace_may_access, the same check that gates the denied process_vm_readv/writev/kcmp;
    under `partial` (no user namespace) that check plus the host's yama tunable is the only
    barrier to lifting a live fd out of the agent. Probed by number so a wrapper's own
    failure cannot read as a deny: 438 must be EPERM; 434 fails EINVAL/ESRCH on a bogus pid,
    never EPERM from the filter.
    """
    import platform

    from agent6 import kinds
    from agent6.sandbox import jail

    if platform.machine() not in ("x86_64", "aarch64"):
        pytest.skip(f"pidfd syscall numbers not pinned for {platform.machine()}")
    probe = (
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "def call(nr, *a):\n"
        "    ctypes.set_errno(0)\n"
        "    rc = libc.syscall(ctypes.c_long(nr), *[ctypes.c_long(x) for x in a])\n"
        "    return rc, ctypes.get_errno()\n"
        # pidfd_getfd(-1, -1, 0): a filtered call EPERMs before the kernel
        # validates the bogus args; unfiltered it would be EBADF.
        "print('getfd', *call(438, -1, -1, 0))\n"
        # pidfd_open(-1, 0): EINVAL for the bad pid if allowed, EPERM if filtered.
        "print('open', *call(434, -1, 0))\n"
    )
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path,
            argv=("python3", "-c", probe),
            isolation=level,
            timeout_s=20.0,
        )
    )
    out = res.stdout or ""
    if "getfd" not in out:
        pytest.skip(f"probe did not run: {res.stderr[:200]}")
    getfd = next(ln for ln in out.splitlines() if ln.startswith("getfd"))
    assert getfd.split()[1] == "-1", f"pidfd_getfd reached the kernel: {getfd}"
    assert getfd.split()[2] == "1", f"pidfd_getfd denied by something other than seccomp: {getfd}"
    open_line = next(ln for ln in out.splitlines() if ln.startswith("open"))
    assert open_line.split()[2] != "1", (
        f"the jail denies pidfd_open, the harmless handle: {open_line}"
    )


@pytest.mark.parametrize("level", ["partial", "full"])
def test_io_uring_and_userfaultfd_are_denied(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """io_uring_setup and userfaultfd are EPERM at both levels; memfd_create stays allowed.

    io_uring's ops run in kernel worker threads seccomp never sees, so denying setup is the
    complete block (enter/register need a ring only setup creates); userfaultfd is the
    race-window primitive kernel UAF exploits lean on; memfd_create is ordinary anonymous
    memory real toolchains use. Probed by number so a wrapper's own failure cannot read as a
    deny.
    """
    import platform

    from agent6 import kinds
    from agent6.sandbox import jail

    # (io_uring_setup, userfaultfd, memfd_create) per arch.
    by_arch = {"x86_64": (425, 323, 319), "aarch64": (425, 282, 279)}
    if platform.machine() not in by_arch:
        pytest.skip(f"syscall numbers not pinned for {platform.machine()}")
    iouring, uffd, memfd = by_arch[platform.machine()]
    probe = (
        "import ctypes\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "def call(nr, *a):\n"
        "    ctypes.set_errno(0)\n"
        "    libc.syscall(ctypes.c_long(nr), *[ctypes.c_long(x) for x in a])\n"
        "    return ctypes.get_errno()\n"
        f"print('iouring', call({iouring}, 0, 0))\n"  # setup(0 entries, NULL params)
        f"print('uffd', call({uffd}, 0))\n"
        f"print('memfd', call({memfd}, 0, 0))\n"  # bad name ptr -> EFAULT if allowed
    )
    res = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path,
            argv=("python3", "-c", probe),
            isolation=level,
            timeout_s=20.0,
        )
    )
    out = res.stdout or ""
    if "iouring" not in out:
        pytest.skip(f"probe did not run: {res.stderr[:200]}")
    errs = dict(ln.split() for ln in out.splitlines() if ln and not ln.startswith("Traceback"))
    assert errs["iouring"] == "1", f"io_uring_setup reached the kernel (errno {errs['iouring']})"
    assert errs["uffd"] == "1", f"userfaultfd reached the kernel (errno {errs['uffd']})"
    assert errs["memfd"] != "1", f"the jail denies memfd_create (errno {errs['memfd']})"


def test_serve_launcher_refuses_a_request_with_an_unknown_field(tmp_path: pathlib.Path) -> None:
    """The serve-mode ChildRequest refuses an unknown field, like Policy.

    A field this binary does not know is version skew with the Python side; dropping it
    silently could drop a confinement the caller meant to set.
    """
    import json
    import subprocess

    from agent6.config import model as config_model
    from agent6.sandbox import jail_launcher
    from agent6.tools import policy

    spec = jail_launcher.policy_spec(
        policy.jail_policy(tmp_path, config_model.Config(), "full", ("/bin/true",), network="none")
    )
    spec["mode"] = "serve"
    req = {
        "kind": "background",
        "argv": ["/bin/true"],
        "memory_limit_mib": 0,
        "a_field_from_a_newer_agent6": 1,
    }
    proc = subprocess.run(
        [str(jail_launcher.require_jail_binary())],
        input=(json.dumps(spec) + "\n" + json.dumps(req) + "\n").encode(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    combined = (proc.stdout + proc.stderr).decode(errors="replace")
    assert "unknown field" in combined.lower(), combined[:300]
    assert "a_field_from_a_newer_agent6" in combined


def test_partial_reads_the_device_nodes_but_not_the_hosts_dev_shm(tmp_path: pathlib.Path) -> None:
    """`partial` grants the device nodes one by one; a rule on `/dev` covered the host's `/dev/shm`.

    The host's `/dev/shm` holds every process of this user's shared memory, readable to a
    jailed command through the directory rule.
    """
    from agent6.config import model as config_model
    from agent6.sandbox import jail
    from agent6.tools import policy

    shm = pathlib.Path("/dev/shm")
    if not (shm.is_dir() and os.access(shm, os.W_OK)):
        pytest.skip("/dev/shm not usable as a probe target")
    probe = shm / "agent6-partial-shm-probe"
    probe.write_text("secret\n", encoding="utf-8")
    try:
        res = jail.run_in_jail(
            policy.jail_policy(
                tmp_path,
                config_model.Config(),
                "partial",
                (
                    "sh",
                    "-c",
                    f"cat {probe} 2>&1; ls /dev/shm 2>&1; cat /dev/null && echo null-ok;"
                    " head -c 1 /dev/urandom | wc -c",
                ),
                network="none",
            )
        )
    finally:
        probe.unlink(missing_ok=True)
    out = res.stdout
    assert "secret\n" not in out and out.count("Permission denied") == 2, out
    assert "null-ok" in out and out.rstrip().endswith("1"), out
