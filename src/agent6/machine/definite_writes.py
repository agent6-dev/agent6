# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The variables every path from `initial` writes before a state, and the reads that come first.

A `[vars.code]` or `[vars.agent]` variable without a `default` has no value until a state
writes it, and a `tool` or `agent` state writes its `output` on its `ok` edge only. A reference
inside `has()` is not a read, nor is one after `has()` of its variable in an `and` or after
`not has()` in an `or`: `has()` is False for an absent variable, and the chain stops there.
"""

from __future__ import annotations

import ast
import collections
from collections.abc import Iterator

from agent6.machine import predicate as machine_predicate
from agent6.machine import schema
from agent6.machine import template as machine_template


def _unset_at_start(spec: schema.MachineSpec) -> frozenset[str]:
    """Return the variables an instance starts without: code and agent ones with no default."""
    owned = (*spec.vars.code.items(), *spec.vars.agent.items())
    return frozenset(name for name, var in owned if var.default is None)


def _out_edges(spec: schema.MachineSpec) -> dict[str, list[schema.Edge]]:
    """Return each state's edges to declared states."""
    out: dict[str, list[schema.Edge]] = {}
    for edge in schema.edges(spec):
        if edge.dst in spec.states:
            out.setdefault(edge.src, []).append(edge)
    return out


def _edge_writes(spec: schema.MachineSpec, edge: schema.Edge) -> frozenset[str]:
    """Return the variable an edge writes: a tool's or agent's `output`, on `ok` only."""
    state = spec.states[edge.src]
    if edge.label != "ok" or not isinstance(state, (schema.ToolState, schema.AgentState)):
        return frozenset()
    return frozenset() if state.output is None else frozenset({state.output})


def written_on_arrival(spec: schema.MachineSpec) -> dict[str, frozenset[str]]:
    """Return, per reachable state, the variables every path to it wrote.

    Args:
        spec: The machine.

    Returns:
        The written variables by state; an unreachable state has no entry.
    """
    if spec.initial not in spec.states:
        return {}
    out = _out_edges(spec)
    arrival: dict[str, frozenset[str]] = {spec.initial: frozenset()}
    queue = [spec.initial]
    while queue:
        src = queue.pop()
        for edge in out.get(src, ()):
            here = arrival[src] | _edge_writes(spec, edge)
            if edge.dst in arrival:
                here &= arrival[edge.dst]
                if here == arrival[edge.dst]:
                    continue
            arrival[edge.dst] = here
            queue.append(edge.dst)
    return arrival


def _template_reads(text: str) -> Iterator[machine_predicate.Reference]:
    """Yield the references a template reads; a malformed one yields none."""
    try:
        parsed = machine_template.parse_template(text)
    except machine_template.TemplateError:
        return  # the template check reports it
    for part in parsed.parts:
        if isinstance(part, machine_template.Interp):
            yield part.ref


def _guards(term: ast.expr, op: ast.boolop) -> frozenset[str]:
    """Return the variables present whenever the term lets the rest of its `op` chain run."""
    if isinstance(term, ast.BoolOp) and type(term.op) is type(op):
        return frozenset[str]().union(*(_guards(value, op) for value in term.values))
    if isinstance(op, ast.Or):
        if not (isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not)):
            return frozenset()
        term = term.operand
    if isinstance(term, ast.Call) and isinstance(term.func, ast.Name) and term.func.id == "has":
        return frozenset({machine_predicate.as_reference(term.args[0]).root})
    return frozenset()


def _predicate_reads(
    node: ast.expr, guarded: frozenset[str] = frozenset()
) -> Iterator[machine_predicate.Reference]:
    """Yield the references a predicate node reads outside `has()` and the variables guarded."""
    if isinstance(node, (ast.Name, ast.Attribute)):
        reference = machine_predicate.as_reference(node)
        if reference.root not in guarded:
            yield reference
        return
    if isinstance(node, ast.BoolOp):
        for term in node.values:
            yield from _predicate_reads(term, guarded)
            guarded |= _guards(term, node.op)
        return
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "has":
            return
        children: list[ast.AST] = list(node.args)
    else:
        children = list(ast.iter_child_nodes(node))
    for child in children:
        if isinstance(child, ast.expr):
            yield from _predicate_reads(child, guarded)


def _reads(state: schema.StateSpec) -> Iterator[machine_predicate.Reference]:
    """Yield every reference a visit to the state reads, before its own output is written."""
    texts: list[str] = [state.notify.message] if state.notify is not None else []
    if isinstance(state, schema.AgentState):
        texts.append(state.prompt)
    elif isinstance(state, schema.ToolState):
        texts.extend(state.command)
    elif isinstance(state, schema.WaitState):
        texts.extend(text for text in (state.delay_s, state.until) if text is not None)
    elif isinstance(state, schema.TerminalState):
        texts.append(state.reason)
    else:
        for clause in state.when:
            if clause.if_ is None:
                continue
            try:
                parsed = machine_predicate.parse_predicate(clause.if_)
            except machine_predicate.PredicateError:
                continue  # the predicate check reports it
            yield from _predicate_reads(parsed.tree.body)
    for text in texts:
        yield from _template_reads(text)


def _unwritten_path(spec: schema.MachineSpec, target: str, variable: str) -> list[schema.Edge]:
    """Return a shortest path from `initial` to the state on which no edge writes the variable."""
    out = _out_edges(spec)
    via: dict[str, schema.Edge | None] = {spec.initial: None}
    queue = collections.deque([spec.initial])
    while queue and target not in via:
        src = queue.popleft()
        for edge in out.get(src, ()):
            if edge.dst not in via and variable not in _edge_writes(spec, edge):
                via[edge.dst] = edge
                queue.append(edge.dst)
    path: list[schema.Edge] = []
    while (edge := via[target]) is not None:
        path.append(edge)
        target = edge.src
    return path[::-1]


def read_before_write_problems(spec: schema.MachineSpec) -> list[str]:
    """Return one problem per state and variable it reads where some path has not written it.

    Args:
        spec: The machine.

    Returns:
        The problems, in state order; empty when every read follows a write on every path.
    """
    unset = _unset_at_start(spec)
    arrival = written_on_arrival(spec) if unset else {}
    problems: list[str] = []
    for name, state in spec.states.items():
        if name not in arrival:
            continue  # unreachable: the graph check reports it
        unwritten = unset - arrival[name]
        for variable in dict.fromkeys(r.root for r in _reads(state) if r.root in unwritten):
            lead = f"state {name!r} reads {variable!r} before any state writes it"
            if name == spec.initial:
                problems.append(f"{lead}, as the initial state; give it a default")
                continue
            path = _unwritten_path(spec, name, variable)
            hops = " -> ".join([*(f"{edge.src} ({edge.label})" for edge in path), name])
            problems.append(
                f"{lead}, on the path {hops}; write it on every path to {name!r},"
                " or give it a default"
            )
    return problems
