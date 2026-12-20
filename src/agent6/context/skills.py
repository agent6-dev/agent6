# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Discover skills in the SKILL.md format from the operator's directories.

A skill is a directory holding a `SKILL.md` whose frontmatter carries `name`
and `description`. A leaf: it scans, parses the two fields and applies the
operator's state map; where the content goes is the consumers' business. The
frontmatter is YAML, read by PyYAML's pure-Python parser into text, lists and
maps; a block it refuses is a warning, never a crash.
"""

from __future__ import annotations

import dataclasses
import pathlib
import stat
import unicodedata
from collections.abc import Iterator, Mapping, Sequence

import yaml
from yaml import reader as yaml_reader

from agent6 import errors, name_rule

# The name rule, as discovery's warning and the skills verbs' refusals print it.
SKILL_NAME_RULE = f"a skill name must be {name_rule.RULE}, and equal its skill directory name"
# The agentskills.io description limit: the prompt's skill index lists a description up to it.
DESCRIPTION_MAX_CHARS = 1024
# The frontmatter block agent6 parses, in characters; a longer one is refused unparsed.
FRONTMATTER_MAX_CHARS = 16_384
# Deeper lists and maps are refused: measured skills nest 6 at most, and depth slows PyYAML.
FRONTMATTER_MAX_DEPTH = 8
# The keys agent6 reads, as text.
_TEXT_KEYS = ("name", "description")
# The refusal of an escape past U+10FFFF, or of a surrogate such as `\uD800`.
_NO_CHARACTER = "not YAML: an escape that names no character"


class FrontmatterError(errors.OperatorError):
    """A SKILL.md frontmatter block that agent6 does not read."""


@dataclasses.dataclass(frozen=True, slots=True)
class Skill:
    """One discovered skill.

    Attributes:
        name: The frontmatter name.
        description: The frontmatter description.
        dir: The skill's directory.
        text: The whole SKILL.md.
    """

    name: str
    description: str
    dir: pathlib.Path
    text: str


@dataclasses.dataclass(frozen=True, slots=True)
class SkillSearch:
    """The ordered inputs to discovery and state resolution for one execution."""

    dirs: tuple[pathlib.Path, ...]
    hidden: tuple[pathlib.Path, ...]
    state: tuple[tuple[str, str], ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ResolvedSkills:
    """Discovery output after the operator's state map is applied.

    Attributes:
        enabled: The skills the system-prompt index offers on demand.
        always: The skills whose full text is injected instead.
        warnings: What discovery could not load or resolve.
        discovered: All discovered skills, including disabled ones whose links can be writable.
        search: The effective search, or None without discovery.
    """

    enabled: tuple[Skill, ...]
    always: tuple[Skill, ...]
    warnings: tuple[str, ...]
    discovered: tuple[Skill, ...] = ()
    search: SkillSearch | None = None


def parse_frontmatter(text: str) -> dict[str, str]:
    """Return the text values of a SKILL.md frontmatter's top-level keys.

    A key agent6 does not read may hold a list or a map; it is left out.

    Args:
        text: The whole SKILL.md.

    Returns:
        Each top-level key whose value is text; `name` and `description` lose their leading
        and trailing whitespace, such as the final line break YAML keeps after `|` or `>`.

    Raises:
        FrontmatterError: The block is missing, unclosed, over the size cap or refused, or
            `name` or `description` is not text or holds a control character other than a
            line feed or a tab.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise FrontmatterError("no frontmatter block (file must start with ---)")
    end = next((i for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None)
    if end is None:
        raise FrontmatterError("unclosed frontmatter block (no closing ---)")
    block = "".join(lines[1:end])
    if len(block) > FRONTMATTER_MAX_CHARS:
        raise FrontmatterError(
            f"the frontmatter block is {len(block):,} characters,"
            f" over the {FRONTMATTER_MAX_CHARS:,} agent6 reads"
        )
    values = _read_map(block)
    for key in _TEXT_KEYS:
        if not isinstance(value := values.get(key, ""), str):
            raise FrontmatterError(f"frontmatter key {key!r} is not text")
        # Every surface prints these; ESC, DEL or a C1 such as CSI would drive the terminal.
        if any(unicodedata.category(ch) == "Cc" and ch not in "\n\t" for ch in value):
            raise FrontmatterError(f"frontmatter key {key!r} holds a control character")
    return {
        key: value.strip() if key in _TEXT_KEYS else value
        for key, value in values.items()
        if isinstance(value, str)
    }


type _Collection = dict[str, _Value] | list[_Value]
type _Value = str | _Collection


def _read_map(block: str) -> dict[str, _Value]:
    """Build the block's map from PyYAML's parser events, refusing as they arrive.

    The base loader's parser constructs nothing; this pass builds text, lists and maps
    only, so a tag changes nothing.

    Args:
        block: The frontmatter between its `---` lines; it starts on the file's line 2.

    Returns:
        The top-level map, empty for an empty block.

    Raises:
        FrontmatterError: The block is not YAML, or `_refusal` refuses one of its nodes.
    """
    documents: list[_Value] = []
    stack: list[_Collection] = [documents]  # the open collections
    keys: list[str | None] = [None]  # each open map's key that awaits its value
    try:
        for event in _events(block):
            if isinstance(event, yaml.CollectionEndEvent):
                stack.pop()
                keys.pop()
            if not isinstance(event, yaml.NodeEvent):
                continue
            top, key = stack[-1], keys[-1]
            if why := _refusal(event, top, key, len(stack)):
                raise FrontmatterError(f"{_where(event)}: {why}")
            if isinstance(event, yaml.ScalarEvent) and isinstance(top, dict) and key is None:
                keys[-1] = event.value
                continue
            value: _Value = []
            if isinstance(event, yaml.ScalarEvent):
                value = event.value
            elif isinstance(event, yaml.MappingStartEvent):
                value = {}
            if isinstance(top, list):
                top.append(value)
            elif key is not None:
                top[key] = value
                keys[-1] = None
            if not isinstance(value, str):
                stack.append(value)
                keys.append(None)
    except yaml.MarkedYAMLError as exc:
        raise FrontmatterError(f"{_where(exc)}: not YAML: {exc.problem}") from exc
    except yaml_reader.ReaderError as exc:
        line = block.count("\n", 0, exc.position) + 2
        raise FrontmatterError(f"frontmatter line {line}: not YAML: {exc.reason}") from exc
    root = documents[0] if documents else dict[str, _Value]()
    assert isinstance(root, dict)  # _refusal admits one document, a map
    return root


def _events(block: str) -> Iterator[yaml.Event]:
    """Yield the block's parser events as `yaml.parse` does, with the loader's line at hand.

    Args:
        block: The frontmatter between its `---` lines.

    Yields:
        Each event of PyYAML's pure-Python parser.

    Raises:
        FrontmatterError: An escape names no character.
    """
    loader = yaml.BaseLoader(block)
    try:
        while loader.check_event():
            yield loader.get_event()
    except ValueError as exc:  # PyYAML's scanner passes a `\U` escape's number to chr() unchecked
        raise FrontmatterError(f"frontmatter line {loader.line + 2}: {_NO_CHARACTER}") from exc
    finally:
        loader.dispose()


def _is_utf8(value: str) -> bool:
    """Return whether the text encodes as UTF-8, which a lone surrogate does not."""
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def _refusal(event: yaml.NodeEvent, top: _Collection, key: str | None, depth: int) -> str | None:
    """Return why the reader refuses a node where it stands, or None.

    Args:
        event: A scalar, an alias, or the start of a list or a map.
        top: The innermost open collection: a map, a list, or the list of documents.
        key: The key that awaits a value when `top` is a map.
        depth: How many collections are open, the list of documents included.

    Returns:
        The reason, or None to read the node.
    """
    if isinstance(event, yaml.AliasEvent) or event.anchor is not None:
        return "an anchor or alias, which agent6 does not read"
    if isinstance(event, yaml.ScalarEvent) and not _is_utf8(event.value):
        return _NO_CHARACTER
    if isinstance(top, dict) and key is None:
        if not isinstance(event, yaml.ScalarEvent):
            return "a key that is not text"
        return f"duplicate key {event.value!r}" if event.value in top else None
    if depth == 1 and (top or not isinstance(event, yaml.MappingStartEvent)):
        return "a second document" if top else "not a map of keys"
    deep = isinstance(event, yaml.CollectionStartEvent) and depth > FRONTMATTER_MAX_DEPTH
    return f"nested deeper than {FRONTMATTER_MAX_DEPTH} levels" if deep else None


def _where(source: yaml.Event | yaml.MarkedYAMLError) -> str:
    """Return the file line an event or a parser error names; the block starts on line 2."""
    if isinstance(source, yaml.Event):
        mark = source.start_mark
    else:
        mark = source.problem_mark or source.context_mark
    return f"frontmatter line {mark.line + 2}" if mark else "frontmatter"


def _load_skill(
    skill_dir: pathlib.Path, hidden: Sequence[pathlib.Path] = ()
) -> tuple[Skill | None, list[str]]:
    """Load one skill directory.

    Args:
        skill_dir: The directory holding `SKILL.md`.
        hidden: Resolved trees hidden from runs. A skill whose `SKILL.md` resolves under one
            does not load: its name, description and text would reach the model's prompt.

    Returns:
        The skill, or None when it does not load, and the warnings.
    """
    path = skill_dir / "SKILL.md"
    try:
        real = path.resolve()
        if any(real.is_relative_to(tree) for tree in hidden):
            return None, [f"{path}: not loaded, it resolves to {real}, a path hidden from runs"]
        # The checked path is the one read: the link is not followed a second time.
        text = real.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # Discovery runs at startup; one unreadable file must not take down every run.
        return None, [f"{path}: unreadable ({exc})"]
    try:
        fields = parse_frontmatter(text)
    except FrontmatterError as exc:
        return None, [f"{path}: {exc}"]
    name = fields.get("name", "")
    description = fields.get("description", "")
    if not name or not description:
        return None, [f"{path}: missing required frontmatter name/description"]
    if not name_rule.is_valid(name) or name != skill_dir.name:
        return None, [f"{path}: invalid skill name {name!r}: {SKILL_NAME_RULE}"]
    warnings: list[str] = []
    if (length := len(" ".join(description.split()))) > DESCRIPTION_MAX_CHARS:
        warnings.append(
            f"{path}: the description is {length} characters; the skill index lists the"
            f" first {DESCRIPTION_MAX_CHARS}, the limit of the Agent Skills format"
        )
    return Skill(name=name, description=description, dir=skill_dir, text=text), warnings


def _mode(path: pathlib.Path) -> int | None:
    """Return the path's mode, or None when it does not exist.

    A path the process may not reach raises, where `Path.is_dir` reports it absent
    from Python 3.13 on and discovery would skip it silently.

    Args:
        path: The path; a symlink is followed.

    Returns:
        The `st_mode`, or None when nothing is there.
    """
    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return None


def _is_dir(path: pathlib.Path) -> bool:
    """Return whether the path is a directory, raising when it cannot be reached."""
    return (mode := _mode(path)) is not None and stat.S_ISDIR(mode)


def _is_file(path: pathlib.Path) -> bool:
    """Return whether the path is a regular file, raising when it cannot be reached."""
    return (mode := _mode(path)) is not None and stat.S_ISREG(mode)


def discover_skills(
    dirs: Sequence[pathlib.Path], hidden: Sequence[pathlib.Path] = ()
) -> tuple[tuple[Skill, ...], tuple[str, ...]]:
    """Scan directories for skills, the first directory winning a duplicate name.

    A directory holds skill subdirectories or is a single skill itself; dotted
    entries are ignored and a missing directory is fine.

    Args:
        dirs: The directories, in precedence order.
        hidden: The trees hidden from runs (`agent6.paths.hidden_paths`); a skill that
            resolves under one is left out, with a warning. Empty for the operator's own
            `skills` verbs, which show the operator their files.

    Returns:
        The skills and the warnings.
    """
    hidden = tuple(tree.resolve() for tree in hidden)
    found: dict[str, Skill] = {}
    warnings: list[str] = []
    for base in dirs:
        try:
            if not _is_dir(base):
                continue
            if _is_file(base / "SKILL.md"):
                candidates = [base]
            else:
                candidates = sorted(
                    p
                    for p in base.iterdir()
                    if not p.name.startswith(".") and _is_dir(p) and _is_file(p / "SKILL.md")
                )
        except OSError as exc:
            # Discovery runs at startup; one unlistable dir must not take down every run.
            warnings.append(f"{base}: unreadable ({exc})")
            continue
        for skill_dir in candidates:
            skill, warns = _load_skill(skill_dir, hidden)
            warnings.extend(warns)
            if skill is None:
                continue
            if skill.name in found:
                warnings.append(
                    f"{skill_dir}: duplicate skill name {skill.name!r}"
                    f" (keeping {found[skill.name].dir})"
                )
                continue
            found[skill.name] = skill
    return tuple(found.values()), tuple(warnings)


def skill_search_dirs(
    extra_dirs: Sequence[str], installed_dir: pathlib.Path
) -> tuple[pathlib.Path, ...]:
    """Return the search order: the extra dirs first, so a local checkout wins over an install."""
    return (*(pathlib.Path(d).expanduser() for d in extra_dirs), installed_dir)


def resolve_states(skills: Sequence[Skill], state: Mapping[str, str]) -> ResolvedSkills:
    """Apply the operator's `[skills.state]` map; an absent name is enabled.

    Args:
        skills: The discovered skills.
        state: Each skill's state by name: `enabled`, `disabled` or `always`.

    Returns:
        The resolved skills, with a warning per name the map has and the skills lack.
    """
    warnings = [
        f"[skills.state] names an unknown skill: {name!r}"
        for name in state
        if name not in {s.name for s in skills}
    ]
    enabled = tuple(s for s in skills if state.get(s.name, "enabled") == "enabled")
    always = tuple(s for s in skills if state.get(s.name) == "always")
    return ResolvedSkills(
        enabled=enabled, always=always, warnings=tuple(warnings), discovered=tuple(skills)
    )


def operator_skills(
    enabled: bool,
    extra_dirs: Sequence[str],
    state: Mapping[str, str],
    installed_dir: pathlib.Path,
    *,
    hidden: Sequence[pathlib.Path] = (),
    resolved: ResolvedSkills | None = None,
) -> ResolvedSkills:
    """Return the skills a run has, from `[skills]`.

    The one owner of the master switch: off means no skills anywhere.

    Args:
        enabled: The `[skills].enabled` switch.
        extra_dirs: The `[skills].extra_dirs` search paths.
        state: The `[skills.state]` map.
        installed_dir: Where `agent6 skills install` puts skills.
        hidden: The trees hidden from runs; a skill that resolves under one is left out.
        resolved: This execution's discovery, reusable only for the same search and state.

    Returns:
        The resolved skills.
    """
    if not enabled:
        return ResolvedSkills(enabled=(), always=(), warnings=())
    search = SkillSearch(
        skill_search_dirs(extra_dirs, installed_dir),
        tuple(tree.resolve() for tree in hidden),
        tuple(state.items()),
    )
    if resolved is not None and resolved.search == search:
        return resolved
    found, warns = discover_skills(search.dirs, search.hidden)
    result = resolve_states(found, state)
    return dataclasses.replace(result, warnings=(*warns, *result.warnings), search=search)


def skill_steer_instruction(name: str, args: str) -> str:
    """Return what a `/<skill> [args]` steer asks for, without the skill's text."""
    args_line = f"\nSkill arguments: {args}" if args else ""
    return f"Apply the operator-installed skill {name!r} for the rest of this run.{args_line}"


def skill_steer_payload(name: str, text: str, args: str) -> str:
    """Return the instruction a `/<skill> [args]` steer injects, the skill's text inline."""
    return (
        f'{skill_steer_instruction(name, args)}\n\n<skill name="{name}">\n{text.rstrip()}\n</skill>'
    )


def skill_command(text: str, skills: ResolvedSkills | None) -> tuple[Skill, str] | None:
    """Return the skill a `/<name> [args]` steer names and its arguments, or None."""
    stripped = text.strip()
    if not stripped.startswith("/") or skills is None:
        return None
    word, _, args = stripped[1:].partition(" ")
    for skill in (*skills.enabled, *skills.always):
        if skill.name == word:
            return skill, args.strip()
    return None
