from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import hashlib
import json
import os
import pathlib
import shutil
import socket
import threading

import pytest

from agent6 import errors, pack, pack_manifest, paths, portable
from agent6.config import secret_store, write


def _write(path: pathlib.Path, text: str = "payload", mode: int = 0o640) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    os.utime(path, (1700000000, 1700000000))
    return path


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_session_listing_survives_move(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Imported activity comes from events, and an absent worktree cannot look present."""
    from agent6.sessions import manifest
    from agent6.ui.cli import sessions_list, sessions_show
    from agent6.viewmodel import listing

    source = tmp_path / "source"
    source.mkdir()
    worktree = source / "linked"
    worktree.mkdir()
    (worktree / ".git").write_text("gitdir: elsewhere")
    session = paths.state_dir(source) / "sessions/runs/s1"
    _write(
        session / "manifest.json",
        manifest.SessionManifest(session_id="s1", worktree=worktree).model_dump_json(),
    )
    _write(
        session / "logs.jsonl",
        json.dumps({"type": "session.stop", "ts": "2020-01-02T03:04:05Z"}) + "\n",
    )
    parked = session.parent / "parked"
    _write(
        parked / "manifest.json",
        manifest.SessionManifest(
            session_id="parked", start_ts="2019-01-02T03:04:05Z"
        ).model_dump_json(),
    )
    before = listing.summarize_session_dir(session)
    monkeypatch.chdir(source)
    assert sessions_list.cmd_list(as_json=True) == 0
    original = json.loads(capsys.readouterr().out)[0]
    pack.pack(source)
    dest = tmp_path / "destination"
    dest.mkdir()
    shutil.move(source / ".agent6", dest / ".agent6")
    shutil.rmtree(worktree)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "other-home/state"))
    pack.unpack(dest)
    landed = paths.state_dir(dest) / "sessions/runs/s1"
    os.utime(landed / "logs.jsonl", (1800000000, 1800000000))
    after = listing.summarize_session_dir(landed)
    assert before.last_activity == after.last_activity == 1577934245
    assert (
        listing.session_mtime(parked)
        == listing.session_mtime(landed.parent / "parked")
        == 1546398245
    )
    assert "(worktree)" in before.id_cell(winner=False)
    assert "(worktree)" not in after.id_cell(winner=False)
    assert f"worktree {worktree} not found; resume needs it" in after.id_cell(winner=False)
    refusal = f"worktree {worktree} not found; resume needs it"
    assert refusal in listing.resume_blocker(landed)
    monkeypatch.chdir(dest)
    assert sessions_list.cmd_list(as_json=True) == 0
    imported = json.loads(capsys.readouterr().out)[0]
    assert original["last_activity"] == imported["last_activity"]
    assert original["when"] == imported["when"]
    assert refusal in imported["id_cell"]
    assert sessions_show._cmd_status("s1") == 0
    assert refusal in capsys.readouterr().out


def test_pack_snapshot(tmp_path: pathlib.Path) -> None:
    """A pack carries global settings, installed skills and machines and repo payload.

    It carries the install records beside the installed folders and leaves out the old decisions
    file, locks, transfer hashes and the staging folders a refused install left.
    """
    root = tmp_path / "project"
    root.mkdir()
    cfg = paths.global_config_dir()
    for name in ("config.toml", "ui.toml", "secrets.toml"):
        _write(cfg / name, name)
    _write(paths.data_dir() / "skills/demo/run.sh", mode=0o750)
    _write(paths.data_dir() / "machines/demo/scripts/step.py", mode=0o750)
    _write(paths.data_dir() / "skills/.origin/demo.toml")
    _write(paths.data_dir() / "machines/.origin/demo.toml")
    # A refused install's staging folder, which the name rule tells from an installed one.
    _write(paths.data_dir() / "machines/.staging-x1/machine.asm.toml")
    _write(paths.data_dir() / "skills/.staging-x2/SKILL.md")
    state = paths.state_dir(root)
    for name in ("config.toml", "sessions/runs/s1/journal.jsonl", "memory/a.md", "other"):
        _write(state / name)
    decisions = _write(state / "decisions.md", "old decisions")
    _write(state / "memory/decisions.md", "memory")
    _write(state / "locks/writer", "do not carry")
    _write(paths.cache_dir() / "cache", "do not carry")
    _write(state / "pack-base.json", json.dumps({"repo/other": _digest("base")}))

    pack.pack(root)
    packed = root / ".agent6"
    manifest = json.loads((packed / "pack.json").read_text())
    assert manifest["version"] == 1
    assert manifest["packed_at"].endswith(("Z", "+00:00"))
    assert manifest["origin"] == {
        "host": socket.gethostname(),
        "home": str(paths.effective_user().home),
        "repo_id": paths.repo_id(root),
        "workspace": str(root),
    }
    assert set(manifest["files"]) == {
        "config/config.toml",
        "config/secrets.toml",
        "config/ui.toml",
        "machines/.origin/demo.toml",
        "machines/demo/scripts/step.py",
        "repo/config.toml",
        "repo/memory/a.md",
        "repo/memory/decisions.md",
        "repo/other",
        "repo/sessions/runs/s1/journal.jsonl",
        "skills/.origin/demo.toml",
        "skills/demo/run.sh",
    }
    for name, facts in manifest["files"].items():
        assert facts["sha256"] == hashlib.sha256((packed / name).read_bytes()).hexdigest()
        assert facts["mtime"] == "2023-11-14T22:13:20Z"
        assert facts["base"] == (_digest("base") if name == "repo/other" else None)
    assert (packed / "config").stat().st_mode & 0o777 == 0o700
    assert (packed / "config/secrets.toml").stat().st_mode & 0o777 == 0o600
    assert (packed / "skills/demo/run.sh").stat().st_mode & 0o777 == 0o750
    assert (packed / "machines/demo/scripts/step.py").stat().st_mode & 0o777 == 0o750
    assert (packed / "repo/other").stat().st_mode & 0o777 == 0o640
    assert not (packed / "repo/decisions.md").exists()
    assert (packed / "repo/memory/decisions.md").read_text() == "memory"
    assert decisions.read_text() == "old decisions"
    assert (cfg / "secrets.toml").exists()
    assert (state / "other").exists()


def test_unpack_rejects_old_decisions_manifest(tmp_path: pathlib.Path) -> None:
    """The top-level name is invalid even when the packed file matches its entry."""
    state = paths.state_dir(tmp_path)
    _write(state / "memory/decisions.md")
    pack.pack(tmp_path)
    packed = tmp_path / ".agent6"
    old = _write(packed / "repo/decisions.md")
    manifest = packed / "pack.json"
    data = json.loads(manifest.read_text())
    data["files"]["repo/decisions.md"] = data["files"]["repo/memory/decisions.md"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(errors.PackError, match=r"files\.repo/decisions\.md.*must name"):
        pack.unpack(tmp_path)
    assert old.exists()
    assert not (state / "decisions.md").exists()


def test_pack_rejects_old_decisions_base(tmp_path: pathlib.Path) -> None:
    """A saved base cannot name a file the manifest excludes."""
    base = paths.state_dir(tmp_path) / "pack-base.json"
    _write(base, json.dumps({"repo/decisions.md": _digest("old decisions")}))
    with pytest.raises(errors.PackError, match=r"repo/decisions\.md.*must name"):
        pack.pack(tmp_path)
    assert not (tmp_path / ".agent6/pack.json").exists()


def test_pack_replaces_own_snapshot_and_refuses_foreign(tmp_path: pathlib.Path) -> None:
    file = _write(paths.state_dir(tmp_path) / "note", "first")
    pack.pack(tmp_path)
    file.write_text("second")
    pack.pack(tmp_path)
    packed = tmp_path / ".agent6"
    assert (packed / "repo/note").read_text() == "second"
    manifest_path = packed / "pack.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["origin"]["home"] = "/foreign/home"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(errors.OperatorError, match="unpack first"):
        pack.pack(tmp_path)
    assert (packed / "repo/note").read_text() == "second"


@pytest.mark.parametrize(
    ("packed", "base", "home", "outcome"),
    [
        ("p", None, None, "move"),
        ("p", None, "p", "keep"),
        ("p", "b", "b", "move"),
        ("b", "b", "h", "keep"),
        ("p", None, "h", "conflict"),
        ("p", "b", "h", "conflict"),
    ],
)
def test_three_way_rule(packed: str, base: str | None, home: str | None, outcome: str) -> None:
    assert pack.choose_file(packed, base, home) == outcome


@pytest.mark.parametrize("cross_device", [False, True])
def test_unpack_rekeys_and_moves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cross_device: bool
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    state = paths.state_dir(source)
    _write(state / "memory/note.md")
    _write(paths.secrets_path(), "secret", 0o600)
    machine = _write(paths.data_dir() / "machines/demo/machine.asm.toml", "machine")
    pack.pack(source)
    dest = tmp_path / "destination"
    dest.mkdir()
    kept = _write(paths.state_dir(dest) / "unrelated", "keep")
    shutil.move(source / ".agent6", dest / ".agent6")
    paths.secrets_path().unlink()
    machine.unlink()
    if cross_device:

        def exdev(*args: object, **kwargs: object) -> None:
            raise OSError(errno.EXDEV, "cross device")

        monkeypatch.setattr(os, "rename", exdev)
    result = pack.unpack(dest)
    landed = paths.state_dir(dest) / "memory/note.md"
    assert landed.read_text() == "payload"
    assert landed.stat().st_mtime == 1700000000
    assert landed.stat().st_mode & 0o777 == 0o640
    assert paths.secrets_path().stat().st_mode & 0o777 == 0o600
    assert paths.secrets_path().stat().st_uid == os.getuid()
    assert kept.read_text() == "keep"
    assert not (dest / ".agent6").exists()
    assert (state / "memory/note.md").exists()
    assert machine.read_text() == "machine"
    assert result.origin.workspace == str(source)
    assert len(result.moved) == 3
    assert json.loads((paths.state_dir(dest) / "pack-base.json").read_text()) == {
        "repo/memory/note.md": _digest("payload"),
        "config/secrets.toml": _digest("secret"),
        "machines/demo/machine.asm.toml": _digest("machine"),
    }


def test_unpack_conflicts_are_all_reported_before_any_move(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    _write(state / "a", "old a")
    _write(state / "b", "old b")
    _write(state / "absent", "move me")
    pack.pack(tmp_path)
    (state / "absent").unlink()
    for name in ("a", "b"):
        (state / name).write_text("new " + name)
    with pytest.raises(errors.OperatorError) as caught:
        pack.unpack(tmp_path)
    text = str(caught.value)
    for name in ("a", "b"):
        assert str(state / name) in text
        assert str(tmp_path / ".agent6/repo" / name) in text
    assert "2023-11-14T22:13:20" in text
    assert "hand-merge" in text.lower() and "delete" in text
    assert not (state / "absent").exists()
    assert (tmp_path / ".agent6/repo/absent").exists()


@pytest.mark.parametrize(
    ("packed", "base", "home", "wanted"),
    [
        ("same", None, "same", "same"),
        ("changed", "base", "base", "changed"),
        ("base", "base", "home edit", "home edit"),
    ],
)
def test_unpack_three_way_files(
    tmp_path: pathlib.Path, packed: str, base: str | None, home: str, wanted: str
) -> None:
    state = paths.state_dir(tmp_path)
    note = _write(state / "note", packed)
    if base:
        _write(state / "pack-base.json", json.dumps({"repo/note": _digest(base)}))
    pack.pack(tmp_path)
    note.write_text(home)
    inode = note.stat().st_ino
    pack.unpack(tmp_path)
    assert note.read_text() == wanted
    if wanted == home:
        assert note.stat().st_ino == inode
    assert json.loads((state / "pack-base.json").read_text())["repo/note"] == _digest(packed)


@pytest.mark.parametrize(
    ("field", "value"), [("version", 2), ("packed_at", "bad"), ("files", {"../escape": {}})]
)
def test_bad_manifest_names_field(tmp_path: pathlib.Path, field: str, value: object) -> None:
    pack.pack(tmp_path)
    manifest = tmp_path / ".agent6/pack.json"
    data = json.loads(manifest.read_text())
    data[field] = value
    manifest.write_text(json.dumps(data))
    with pytest.raises(errors.OperatorError, match=field):
        pack.unpack(tmp_path)
    assert manifest.exists()


def test_hand_merged_or_deleted_pack_file_can_be_retried(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    _write(state / "note", "original")
    _write(state / "deleted", "original")
    pack.pack(tmp_path)
    (tmp_path / ".agent6/repo/note").write_text("merged")
    (state / "note").unlink()
    (tmp_path / ".agent6/repo/deleted").unlink()
    pack.unpack(tmp_path)
    assert (state / "note").read_text() == "merged"
    assert (state / "deleted").read_text() == "original"


def test_pack_streams_files_over_64_mib(tmp_path: pathlib.Path) -> None:
    large = _write(paths.state_dir(tmp_path) / "large", "")
    with large.open("wb") as stream:
        stream.truncate(65 * 1024 * 1024)
    manifest = pack.pack(tmp_path)
    with large.open("rb") as stream:
        assert (
            manifest.files["repo/large"].sha256 == hashlib.file_digest(stream, "sha256").hexdigest()
        )


@pytest.mark.parametrize("home_text", ["secret", "home edit"])
def test_kept_secrets_are_private_and_owned_by_the_importer(
    tmp_path: pathlib.Path, home_text: str
) -> None:
    """Keeping home bytes still installs secrets through a fresh private descriptor."""
    secret = _write(paths.secrets_path(), "secret", 0o600)
    _write(
        paths.state_dir(tmp_path) / "pack-base.json",
        json.dumps({"config/secrets.toml": _digest("secret")}),
    )
    pack.pack(tmp_path)
    _write(secret, home_text, 0o644)
    result = pack.unpack(tmp_path)
    assert secret in result.kept
    assert secret.read_text() == home_text
    assert secret.stat().st_mode & 0o777 == 0o600
    assert secret.stat().st_uid == os.getuid()
    assert secret.stat().st_mtime == 1700000000


def test_manifest_version_is_required(tmp_path: pathlib.Path) -> None:
    pack.pack(tmp_path)
    manifest = tmp_path / ".agent6/pack.json"
    data = json.loads(manifest.read_text())
    del data["version"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(errors.PackError, match="version"):
        pack.unpack(tmp_path)
    assert manifest.exists()


@pytest.mark.parametrize("source", ["secrets", "manifest", "base"])
def test_special_inputs_refuse_before_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A FIFO at a fixed input path must not block the transfer on an open."""
    if source == "manifest":
        pack.pack(tmp_path)
        file = tmp_path / ".agent6/pack.json"
        file.unlink()
    elif source == "base":
        file = paths.state_dir(tmp_path) / "pack-base.json"
    else:
        file = paths.secrets_path()
    file.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(file)
    original_open = pathlib.Path.open

    def guard(path: pathlib.Path, *args: object, **kwargs: object) -> object:
        assert path != file, "attempted to open a non-regular input"
        return original_open(path, *args, **kwargs)  # pyrefly: ignore[no-matching-overload]

    monkeypatch.setattr(pathlib.Path, "open", guard)
    with pytest.raises(errors.PackError, match="regular file"):
        if source == "manifest":
            pack.unpack(tmp_path)
        else:
            pack.pack(tmp_path)


@pytest.mark.parametrize("kind", ["config", "secrets", "repo_config"])
def test_unpack_serializes_a_writer_between_preflight_and_move(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A config or connect write started after preflight must survive the import."""
    other = tmp_path / "other"
    other.mkdir()
    root = tmp_path / "repo"
    root.mkdir()
    if kind == "secrets":
        target = secret_store.save_secret("test", "packed")
    elif kind == "config":
        assert write.set_config_value(other, "compaction.summary_max_tokens", "1000") is None
        target = paths.global_config_path()
    else:
        assert (
            write.set_config_value(root, "compaction.summary_max_tokens", "1000", to_repo=True)
            is None
        )
        target = paths.repo_config_path(root)
    pack.pack(root)
    target.unlink()
    attempted = threading.Event()
    acquire = portable._acquire_lock

    def signal_attempt(lock: pathlib.Path) -> int | None:
        if threading.current_thread() is not threading.main_thread():
            attempted.set()
        return acquire(lock)

    monkeypatch.setattr(portable, "_acquire_lock", signal_attempt)

    def writer() -> None:
        if kind == "secrets":
            secret_store.save_secret("test", "concurrent")
        elif kind == "config":
            assert write.set_config_value(other, "compaction.summary_max_tokens", "2000") is None
        else:
            with write.writing_config(target):
                portable.atomic_write(target, "[compaction]\nsummary_max_tokens = 2000\n")

    preflight = pack._preflight
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future: concurrent.futures.Future[None] | None = None

        def race(
            project: pathlib.Path, manifest: pack_manifest.Manifest
        ) -> tuple[pack.FileFacts, ...]:
            nonlocal future
            facts = preflight(project, manifest)
            future = executor.submit(writer)
            assert attempted.wait(timeout=5)
            with contextlib.suppress(concurrent.futures.TimeoutError):
                future.result(timeout=1)
            return facts

        monkeypatch.setattr(pack, "_preflight", race)
        pack.unpack(root)
        assert future is not None
        future.result(timeout=5)
    if kind == "secrets":
        assert secret_store.load_secrets()["providers"]["test"]["api_key"] == "concurrent"
    else:
        assert "2000" in target.read_text()


def test_unpack_refuses_when_a_writer_lock_cannot_be_taken(tmp_path: pathlib.Path) -> None:
    """An unavailable writer lock must not turn unpack into an unserialized overwrite."""
    target = _write(paths.global_config_path(), "packed")
    pack.pack(tmp_path)
    target.unlink()
    target.with_name(target.name + ".lock").symlink_to(tmp_path / "missing")
    with pytest.raises(errors.PackError, match="lock"):
        pack.unpack(tmp_path)
    assert not target.exists()
    assert (tmp_path / ".agent6/config/config.toml").read_text() == "packed"


def test_two_trip_round_trip_does_not_transfer_base_hashes(tmp_path: pathlib.Path) -> None:
    """Unchanged payload crosses two trips without conflicting on transfer bookkeeping."""
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    source_state, dest_state = paths.state_dir(source), paths.state_dir(dest)
    _write(source_state / "note", "payload")
    for _ in range(2):
        pack.pack(source)
        shutil.copytree(source / ".agent6", dest / ".agent6")
        assert pack.unpack(source).moved == ()
        pack.unpack(dest)
        pack.pack(dest)
        shutil.copytree(dest / ".agent6", source / ".agent6")
        assert pack.unpack(dest).moved == ()
        assert pack.unpack(source).moved == ()
    for state in (source_state, dest_state):
        assert (state / "note").read_text() == "payload"
        assert json.loads((state / "pack-base.json").read_text()) == {
            "repo/note": _digest("payload")
        }


def test_pack_refuses_symlinks(tmp_path: pathlib.Path) -> None:
    state = paths.state_dir(tmp_path)
    state.mkdir(parents=True)
    (state / "link").symlink_to(tmp_path)
    with pytest.raises(errors.OperatorError, match="symlink"):
        pack.pack(tmp_path)
