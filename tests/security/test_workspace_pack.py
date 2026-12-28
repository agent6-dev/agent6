from __future__ import annotations

import pathlib

import pytest

from agent6 import errors, kinds, pack, path_safety, paths
from agent6.app import confine
from agent6.config import mcp_sign_in, secret_store
from agent6.config import model as config_model
from agent6.sandbox import jail_launcher
from agent6.sessions import lock
from agent6.tools import dispatch
from agent6.ui.cli import config_secrets


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_the_directory_is_an_ordinary_one_to_the_file_tools(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The start check is a pack's one protection: a tree agent6 keeps there stays readable.

    A rule that hid every `.agent6` path component hid a session's own worktree placed under it.
    """
    tree = tmp_path / ".agent6/worktrees/run-1"
    tree.mkdir(parents=True)
    (tree / "module.py").write_text("def kept_symbol():\n    pass\n")
    d = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config(), isolation=isolation)
    try:
        read = d.dispatch("read_file", {"path": ".agent6/worktrees/run-1/module.py"}).to_wire()
        assert "kept_symbol" in str(read)
        assert ".agent6/" in d.dispatch("read_file", {"path": "."}).to_wire()["entries"]
    finally:
        d.close()
    assert not path_safety.Workspace(tmp_path).is_denied(tree / "module.py")
    assert (
        str(tmp_path / ".agent6")
        not in jail_launcher.policy_spec(kinds.JailPolicy(cwd=tmp_path, argv=("/bin/true",)))[
            "hide_paths"
        ]
    )


def test_pack_and_unpack_leave_the_directorys_other_names(tmp_path: pathlib.Path) -> None:
    """`pack` deleted every other entry of `.agent6/` and `unpack` removed the directory."""
    kept = tmp_path / ".agent6/worktrees/run-1/file.txt"
    kept.parent.mkdir(parents=True)
    kept.write_text("a session's tree")
    note = paths.state_dir(tmp_path) / "note"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("first")

    pack.pack(tmp_path)
    assert kept.read_text() == "a session's tree"
    assert (tmp_path / ".agent6/repo/note").read_text() == "first"
    pack.pack(tmp_path)  # a second pack replaces its own names only
    assert kept.read_text() == "a session's tree"

    pack.unpack(tmp_path)
    assert kept.read_text() == "a session's tree"
    assert sorted(path.name for path in (tmp_path / ".agent6").iterdir()) == ["worktrees"]


def test_unpack_refuses_an_unlisted_file_in_its_own_areas_only(tmp_path: pathlib.Path) -> None:
    """A file beside the pack is not the pack's; one slipped into `config/` still refuses."""
    pack.pack(tmp_path)
    (tmp_path / ".agent6/plans").mkdir()
    (tmp_path / ".agent6/plans/plan.md").write_text("not a pack file")
    (tmp_path / ".agent6/config/extra.toml").write_text("slipped in")
    with pytest.raises(errors.PackError, match=r"config/extra\.toml") as refused:
        pack.unpack(tmp_path)
    assert "plans" not in str(refused.value)


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_present_pack_refuses_before_exposure_warning(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    manifest = pack.pack(tmp_path)
    refusal = confine.config_refusal(config_model.Config(), isolation, tmp_path)
    assert refusal is not None
    assert manifest.origin.host in refusal and manifest.origin.home in refusal
    assert "agent6 unpack" in refusal and "delete" in refusal


@pytest.mark.parametrize("isolation", ["full", "partial", "none"])
def test_a_nested_pack_refuses_a_start_in_its_own_project_only(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """Each nested checkout's pack refused a run of the outer one, which had to look for it."""
    (tmp_path / ".git").mkdir()
    children = [tmp_path / "child", tmp_path / "other/deeper"]
    for child in children:
        (child / ".git").mkdir(parents=True)
        pack.pack(child)
    assert confine.config_refusal(config_model.Config(), isolation, tmp_path) is None
    for child in children:
        refusal = confine.config_refusal(config_model.Config(), isolation, child)
        assert refusal is not None and refusal.startswith(f"{child / '.agent6'}: a pack")
        assert "agent6 unpack" in refusal and "delete" in refusal


def test_pack_refuses_while_a_user_of_the_checkout_holds_the_lease(tmp_path: pathlib.Path) -> None:
    """A pack made under a live sandbox put the secrets within its commands' reach.

    An `exec --new` started before `agent6 pack` read the packed secret afterwards, under
    `full` and `partial` alike: the startup refusal of a present pack runs only when a command
    starts, and the `full` mask covers only a directory present at jail setup.
    """
    assert lock.hold_workspace(tmp_path)
    with pytest.raises(errors.PackError, match="live"):
        pack.pack(tmp_path)
    assert not (tmp_path / ".agent6").exists()
    lock.release_workspaces()
    pack.pack(tmp_path)
    assert (tmp_path / ".agent6" / "pack.json").exists()


def test_a_user_refuses_while_pack_writes_and_two_users_share(tmp_path: pathlib.Path) -> None:
    """`pack` takes the lease alone; runs, execs and machines hold it shared."""
    writing = lock.exclude_workspace(tmp_path)
    assert writing is not None
    assert not lock.hold_workspace(tmp_path)
    lock.release_single_writer(writing)
    assert lock.hold_workspace(tmp_path)
    assert lock.hold_workspace(tmp_path / "sub")  # the same checkout, the same lease
    assert lock.exclude_workspace(tmp_path) is None


def test_pack_of_a_nested_checkout_needs_the_leases_above_it(tmp_path: pathlib.Path) -> None:
    """A live parent workspace is not bypassed by packing a checkout nested inside it."""
    parent = tmp_path / "parent"
    (parent / ".git").mkdir(parents=True)
    child = parent / "child"
    (child / ".git").mkdir(parents=True)
    assert lock.hold_workspace(parent)
    with pytest.raises(errors.PackError, match=str(parent)):
        pack.pack(child)
    lock.release_workspaces()
    pack.pack(child)
    assert (child / ".agent6" / "pack.json").exists()


def test_a_user_of_a_nested_checkout_stops_a_pack_of_the_workspace_above_it(
    tmp_path: pathlib.Path,
) -> None:
    """A session in a worktree inside the project read a pack written beside it.

    A child's clone under `.agent6/worktrees` sits in the workspace a container mounts, so its
    commands reach the project's `.agent6/config/`: the pack waits for it as for a run of the
    project itself.
    """
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    child = project / ".agent6/worktrees/project-1/run-p1/child-1"
    (child / ".git").mkdir(parents=True)
    assert lock.hold_workspace(child)
    with pytest.raises(errors.PackError, match=str(project)):
        pack.pack(project)
    lock.release_workspaces()
    pack.pack(project)


def test_an_mcp_sign_in_travels_with_a_pack_and_stays_private(tmp_path: pathlib.Path) -> None:
    """`pack` carries `secrets.toml` whole, so a server's sign-in moves with the provider keys.

    The packed copy and the unpacked file are 0600, the unpack listing names the sign-in's
    fields and shows no value, and the sign-in loads again after the move.
    """
    sign_in = mcp_sign_in.SignIn(
        binding="b1",
        issuer="https://auth.example.com",
        token_endpoint="https://auth.example.com/token",
        revocation_endpoint="",
        iss_supported=True,
        resource="https://mcp.example.com/mcp",
        client_id="client-1",
        client_secret="",
        client_auth="none",
        access_token="mcp-access-do-not-show",
        refresh_token="mcp-refresh-do-not-show",
        issued_at=1.0,
        expires_at=None,
        scope="",
        scope_wanted="",
    )
    mcp_sign_in.save("tracker", sign_in)
    paths.global_config_path().write_text(
        '[mcp.servers.tracker]\nurl = "https://mcp.example.com/mcp"\n'
    )
    key = "mcp.servers.tracker.headers.X-Key"
    assert config_secrets.write_value(key, "private-header", ()) == 0
    pack.pack(tmp_path)
    packed = tmp_path / ".agent6/config/secrets.toml"
    assert packed.stat().st_mode & 0o777 == 0o600
    paths.secrets_path().unlink()

    listed = pack.preview(tmp_path).settings["config/secrets.toml"]
    assert key in {s.key for s in listed}
    access = next(s for s in listed if s.key == "mcp.servers.tracker.access_token")
    assert access.value == "" and all(s.value == "" for s in listed)
    pack.unpack(tmp_path)
    assert paths.secrets_path().stat().st_mode & 0o777 == 0o600
    assert mcp_sign_in.load("tracker") == sign_in
    assert secret_store.load_secrets()["mcp"]["servers"]["tracker"]["headers"] == {
        "X-Key": "private-header"
    }
