# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The machine-authoring grammar reference.

The complete `.asm.toml` grammar and a worked example, handed to the model by
`agent6 machine create`; `machine.authoring` assembles the per-attempt prompt around it.
"""

from __future__ import annotations

MACHINE_AUTHOR_GUIDE = """\
# agent6 state-machine (.asm.toml) authoring guide

A machine is a small, deterministic program whose building blocks are
tool calls, agent6 agent runs, timed waits, and branches. It is
plain TOML. Author one complete machine per task.

## File skeleton

    machine = "kebab-case-name"       # 1-64 of a-z, 0-9, single hyphens
    version = 1                       # always 1
    initial = "<state name>"          # the entry state

    [budget]
    max_usd = 1.0                     # optional cap on metered spend (see below)
    max_transitions = 100             # > 0; hard cap on state hops

  `max_usd` (optional, > 0) caps the machine's cumulative METERED spend
  (provider-reported cost, else price x tokens). A state whose model has
  no price data is bounded by the operator config's
  `[budget].max_tokens_fallback` instead, so the machine runs on any
  model. `max_transitions` is the always-binding runaway guard.

## The blackboard: three owner tables (write-authorization, one read namespace)

Variables live under exactly one owner table. The owner controls who may
WRITE; reads are a single flat namespace (refer to a variable by its BARE
name everywhere, never `vars.code.x`).

    [vars.operator]                   # constants; READ-ONLY at runtime
    threshold = { type = "int", value = 3 }

    [vars.code]                       # written only by `tool` states
    scan = { type = "scan_result" }

    [vars.agent]                      # written only by `agent` states
    verdict = { type = "verdict" }

Rules:
  - Names are globally unique across the three tables. Identifiers match
    `^[a-z][a-z0-9_]*$`.
  - Reserved names (cannot be used): vars, operator, code, agent.
  - operator vars use `value = ...`; code/agent vars may set `default = ...`.
  - A code/agent var without a `default` has no value until a state writes it.
    Every path to a state that reads it must pass through a state that writes
    it, and a state writes its `output` on `ok` only.
    `has(x)` is not a read, nor is `has(x) and x.f`.
  - A `value` or `default` of a record type sets every required field.

## Types and schemas

Field types: `str`, `int`, `float`, `bool`, `list[<scalar>]`, `json`
(opaque, not navigable), or the name of a `[schemas.*]` record (recursive).

    [schemas.scan_result]
    items = "list[str]"

    [schemas.verdict]
    approved = "bool"
    note = "str"
    # optional field:           reason = { type = "str", optional = true }
    # string enum:              level  = { type = "str", enum = ["low", "high"] }

To navigate `somevar.field` you MUST give `somevar` a record type via a
schema. Opaque `json` cannot be dotted.

## States

Each state is `[states.<name>]` with a `kind`. Names match the identifier
grammar. Terminal states end the machine.

### tool: run a command
    [states.scan]
    kind = "tool"
    command = ["scan", "{{ threshold }}"]   # argv; see templating below
    output = "scan"                          # optional: the [vars.code] var stdout fills
    timeout_s = 5
    on = { ok = "check", nonzero = "stop_fail", timeout = "stop_fail" }

  tool labels are exactly: ok, nonzero, timeout.
  With `output`, the command prints ONE JSON value of that variable's type on
  stdout and exits 0: an object for a record, `3` for an int, `"text"` for a
  str, `["a", "b"]` for a list[str], anything for `json`. A record is checked
  strictly: every required field present, no undeclared field. Read its
  fields as `scan.items`. Without `output`, stdout is not read.

### agent: run a nested agent6 loop
    [states.review]
    kind = "agent"
    mode = "read_only"                      # default; "run" enables coding tools
    # The state runs the worker role; every call requires `models.default`.
    # `[states.review.config.models.default]` sets this state's baseline.
    # `config.models.worker`, `planner`, `reviewer` and `helper` override its fields.
    # A model route is `model = "provider/model"`; the provider must be configured.
    prompt = "Review the change and return a verdict."
    output = "verdict"                       # required: a [vars.agent] record var
    timeout_s = 600
    on = { ok = "route", failed = "stop_fail", budget_exhausted = "halt", timeout = "expired" }

  agent labels are exactly: ok, failed, budget_exhausted, timeout.
  The `output` variable's schema is the finish_session contract: the result
  must carry every required field and no undeclared one.
  An agent state may write ONLY [vars.agent] vars.
  By default an agent state uses `mode = "read_only"`, a structured-output judge (classify /
  score / decide -> a finish_session result; it cannot edit the repo). For a state
  that must do real coding work, add `mode = "run"` to give it the full edit and
  verify tool set; the harness commits its edits.

### branch: route on predicates (MUST be total)
    [states.check]
    kind = "branch"
    when = [
      { if = "len(scan.items) == 0", goto = "stop_ok" },
      { else = true, goto = "record" },        # final `else` is REQUIRED
    ]

  Predicate allow-list: comparisons (== != < <= > >=), `and`/`or`/`not`,
  `in`, `len(x)`, `has(x)` (whether a variable has a value or an optional
  field is present), record navigation `x.field`, and literals. NO
  arithmetic, no calls beyond those two, no method calls or
  comprehensions: compute in the state that writes the var, then branch
  on the stored value.

### wait: pause until an instant or a poke
    [states.poll]
    kind = "wait"
    delay_s = "{{ interval }}"   # OR  until = "2026-01-01T00:00:00Z"
    on = { tick = "scan", signal = "scan" }

  `delay_s` is a one-shot delay from state entry, in positive integer seconds.
  It accepts a bare integer, a string, or a template.
  To repeat, route back to the wait state.
  Resume keeps the persisted deadline instead of restarting the delay.
  Declare at most one of `delay_s` or `until`.
  Timed waits declare exactly the labels tick and signal.
  With neither timer, a wait parks until a poke and declares only signal.

### terminal: stop
    [states.stop_ok]
    kind = "terminal"
    status = "ok"        # "ok" or "failed"
    reason = "done"

## Templating

`{{ ref }}` interpolates a variable or a record field (`{{ scan.count }}`);
`{{ ref | len }}` / `{{ ref | json }}` are the only two filters (both
zero-arg). In an argv list, an element that is EXACTLY `"{{ listvar }}"`
splices the list into N arguments.

## Output ownership wall
  - A state writes exactly one variable: the one its `output` names.
  - `tool`  states may write only `[vars.code]`.
  - `agent` states may write only `[vars.agent]`.
  - `[vars.operator]` is read-only; `branch`/`wait`/`terminal` never write.
  - To keep several values from one step, make the output a record and read
    its fields. To build a value from several fields or a literal, build it
    in the template that reads it, or in the script.

## Accumulating records across iterations (e.g. a paper-trade log)

Two durable stores, both available at every isolation level:

  - The JOURNAL (`machines/<id>/journal.jsonl` under the per-repo state dir) already records every
    transition with its fact (each `tool` stdout, each `agent` payload), so it
    IS a replayable audit log of everything that happened — for free.
  - `$AGENT6_MACHINE_DATA_DIR` is a persistent, WRITABLE directory every `tool`
    script may write to. It's an absolute path valid at every isolation level:
    `open(os.environ["AGENT6_MACHINE_DATA_DIR"] + "/trades.jsonl", "a")`.

For values you branch on or template later, make them a state's output:
keep counters / latest values (the blackboard has NO `list[record]` type —
`list[<scalar>]` elements must be scalars; use a `json` var for an opaque blob).
Don't try to grow an unbounded list of records IN the blackboard — write it to
the data dir (or rely on the journal) and keep just a count/latest in a var.

## Real inputs, secrets & the network

Author scripts that do the REAL task in production — not ones that read canned
data. So:
  - Read live inputs from their real source. For HTTP the standard library is
    enough: `urllib.request` makes real API calls — you do NOT need `requests`.
  - Pass NON-secret config (an endpoint, a user id) as an operator var spliced
    into `command`, e.g. `["python3", "scripts/fetch.py", "{{ feed_url }}"]`.
  - Under `full` and `partial`, a tool gets only `LANG`, `LC_ALL`, `TERM`, `CI`, `PATH`, `HOME`,
    `PYTHONDONTWRITEBYTECODE`, `UV_NO_SYNC`, `AGENT6_MACHINE_DATA_DIR` and the
    operator's configured git identity (`GIT_AUTHOR_*`, `GIT_COMMITTER_*`) by default;
    under `none`, a tool can inherit exported secrets.
    A `tool` state whose command reads any other variable names it:
    `pass_env = ["FEED_TOKEN"]`. Unless the operator's `[machine].allowed_env` lists
    the variable, `agent6 machine run` refuses to start and names the variable.
    Never hard-code a secret in a script or the `.asm.toml`.
  - A state's sandbox is set in its own table, `[states.<name>.config.sandbox]`;
    the machine's `[config.sandbox]` sets it for every state. Neither may be
    wider than the operator's own config, or `agent6 machine run` refuses and
    names the key. A tool that touches the network sets `network = "host"` in
    its table; `network = "session"` in `[config.sandbox]` keeps every other
    state offline under `full` isolation; under any other isolation,
    `agent6 machine run` refuses to start.
  - Persist outputs/state to `$AGENT6_MACHINE_DATA_DIR`. Under `partial`, a
    tool jail cannot create new top-level entries in a workspace that holds
    the bundle. agent6 makes the bundle read-only to tools under `full` and `partial`,
    not under `none`.

## Test every non-trivial script (offline simulation)

Anything a script does that ISN'T a pure function of its argv/stdin is a SEAM
you must be able to control in a test: a network call, the clock
(`time`/`datetime.now`), randomness, reading an external file, a subprocess.
For each script that has a seam, ALSO emit `scripts/<name>_test.py` that:
  1. imports the script,
  2. replaces each seam with a fake — mock the network function, inject a fixed
     time, point file I/O at a `tempfile` dir,
  3. asserts the script's contract (the exact JSON it prints / the file it writes),
  4. exits 0 on success, non-zero on failure, using NO network.

Structure each script so its core logic is a small function the test calls
directly and `main()` only does argv/env/stdout — that makes the seam easy to
patch. Under `full` isolation, `machine create` and `machine test` LINT
(ruff), TYPE-CHECK (pyrefly), and run these tests in a no-network jail: a test
that needs the real network fails in both, and `machine create` sends back a
script that isn't typed or isn't lint-clean. Default to `python3` + the
standard library; you may name another available interpreter in `command`
(`["bash", "scripts/x.sh"]`), but Python is validated most thoroughly — reach
for a third-party package only when stdlib genuinely can't do it, and say in
the state's comment that the operator must install it in the tool's
environment.

## Fault tolerance (machines run for days; transient failures are NORMAL)

A long-running machine WILL hit a down API, a 429, a timeout. Those surface as
labels, and your wiring decides whether one bad tick kills the machine:
  - tool failures: `nonzero` (script printed an error and exited non-zero) and
    `timeout`. Route both BACK to the wait state so the machine simply retries
    next tick: `on = { ok = ..., nonzero = "wait_tick", timeout = "wait_tick" }`.
  - agent failures: `failed` (provider error, malformed output) and `timeout`
    likewise route back to the wait state. Reserve a terminal state for
    `budget_exhausted` only — that one will not heal by retrying.
  - Never route a failure label to an `status = "ok"` terminal, and never wire
    a failure straight back to the SAME fetch state (that is a hot retry loop
    with no delay; going through the wait state is the backoff).
  - Scripts should exit non-zero on failure (stderr message) rather than
    printing fabricated JSON, so a bad tick is a visible `nonzero`, not silent
    garbage stored in the blackboard.

## Worked example: watch a live price feed, record each price at or above a threshold

A complete, valid, PRODUCTION machine: `fetch_price` makes a real HTTP call
(hence `network = "host"` in its sandbox table) with a token from the environment
(hence `pass_env`) and prints a record; `record_buy` appends to the data dir and
prints the running count as a bare int. Each
script ships a `*_test.py` that mocks its seam so the whole machine simulates
offline.

    machine = "price-watch"
    version = 1
    initial = "wait_tick"

    [budget]
    max_usd = 1.0
    max_transitions = 1000

    [config.sandbox]
    network = "session"              # every state offline, except where it says otherwise

    [vars.operator]
    interval_secs = { type = "int", value = 60 }
    feed_url = { type = "str", value = "https://api.example.com/v1/price/BTC" }
    threshold = { type = "float", value = 100000.0 }

    [vars.code]
    quote = { type = "price_result" }
    recorded = { type = "int", default = 0 }

    [schemas.price_result]
    price = "float"

    [states.wait_tick]
    kind = "wait"
    delay_s = "{{ interval_secs }}"
    on = { tick = "fetch_price", signal = "fetch_price" }

    [states.fetch_price]
    kind = "tool"
    command = ["python3", "scripts/fetch_price.py", "{{ feed_url }}"]
    pass_env = ["PRICE_FEED_TOKEN"]         # the one operator variable the script reads
    output = "quote"                        # stdout: {"price": <float>}
    timeout_s = 15
    on = { ok = "decide", nonzero = "wait_tick", timeout = "wait_tick" }

    [states.fetch_price.config.sandbox]
    network = "host"                 # this tool reaches the real API

    [states.decide]
    kind = "branch"
    when = [
      { if = "quote.price >= threshold", goto = "record_buy" },
      { else = true, goto = "wait_tick" },
    ]

    [states.record_buy]
    kind = "tool"
    command = ["python3", "scripts/record_buy.py", "{{ quote.price }}"]
    output = "recorded"                     # stdout: the count, a bare int
    timeout_s = 10
    on = { ok = "wait_tick", nonzero = "wait_tick", timeout = "wait_tick" }

### …and the scripts it references (write ALL of these under `scripts/`)

Real, typed scripts plus an offline test per seam (the network seam in
`fetch_price`, the filesystem seam in `record_buy`).

`scripts/fetch_price.py`:
```python
# Fetch the current price from an HTTP JSON feed. Prints {"price": <float>}.
# The feed URL is argv[1] (an operator var); an optional bearer token comes from
# the PRICE_FEED_TOKEN env var -- secrets belong in the environment, never in the
# machine file. The tool state names it in pass_env and sets network = "host" in
# its sandbox table.
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def fetch_price(url: str, token: str) -> float:
    # GET *url* and return the "price" field as a float (the network seam).
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read())
    return float(payload["price"])


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else ""
    if not url:
        print("usage: fetch_price.py <feed-url>", file=sys.stderr)
        return 1
    try:
        price = fetch_price(url, os.environ.get("PRICE_FEED_TOKEN", ""))
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"price": price}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

`scripts/fetch_price_test.py` — mocks the network seam so it runs offline:
```python
# Offline test for fetch_price.py: mocks the network seam (urlopen) so the
# machine validates without a live feed. Run: python3 scripts/fetch_price_test.py
from __future__ import annotations

import json
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fetch_price  # noqa: E402


class _FakeResp:
    # Stand-in for the urlopen() context manager (the seam we control).
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


def test_parses_price() -> None:
    body = json.dumps({"price": 123.5}).encode()
    with mock.patch.object(fetch_price.urllib.request, "urlopen", return_value=_FakeResp(body)):
        assert fetch_price.fetch_price("https://feed", "") == 123.5


if __name__ == "__main__":
    test_parses_price()
    print("ok")
```

`scripts/record_buy.py`:
```python
# Append a paper trade to $AGENT6_MACHINE_DATA_DIR/trades.jsonl; print the count as JSON.
from __future__ import annotations

import json
import os
import pathlib
import sys
import time


def record(data_dir: pathlib.Path, price: float) -> int:
    # Append one trade and return the running count (the filesystem seam).
    data_dir.mkdir(parents=True, exist_ok=True)
    log = data_dir / "trades.jsonl"
    with log.open("a") as fh:
        fh.write(json.dumps({"price": price, "ts": int(time.time())}) + "\\n")
    return sum(1 for _ in log.open())


def main() -> int:
    price = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    data_dir = pathlib.Path(os.environ.get("AGENT6_MACHINE_DATA_DIR", "."))
    print(json.dumps(record(data_dir, price)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

`scripts/record_buy_test.py` — a tempfile dir replaces the data-dir seam:
```python
# Offline test for record_buy.py: a temp dir replaces the data-dir seam.
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import record_buy  # noqa: E402


def test_appends_and_counts() -> None:
    with tempfile.TemporaryDirectory() as d:
        data = pathlib.Path(d)
        assert record_buy.record(data, 10.0) == 1
        assert record_buy.record(data, 20.0) == 2
        rows = (data / "trades.jsonl").read_text().splitlines()
        assert json.loads(rows[0])["price"] == 10.0


if __name__ == "__main__":
    test_appends_and_counts()
    print("ok")
```

## Common mistakes (each fails `machine check`/`create` or silently misbehaves)
  - Hardcoding `model = "..."` on an `agent` state: it is not a field and the
    file fails to load. Put model, effort and temperature in `config.models.default`
    for inherited settings, or `config.models.worker` to override the driving role.
  - A `tool` that calls the network without `network = "host"` in its own
    `config.sandbox` table, under a `[config.sandbox]` that says `session`: it
    runs network-isolated and the call fails.
  - Hardcoding a secret/token in a script or the `.asm.toml`, or reading one
    from a variable the state's `pass_env` does not name: under `full` and
    `partial`, tools get no other operator variables beyond the defaults.
  - A bare `{{ listvar }}` inside an `agent` prompt or any other string:
    a list only interpolates as `{{ listvar | json }}` (or spliced as a
    standalone argv element). Bare list references fail `machine check`.
  - A test that hits the REAL network: under `full`, tests run with NO network and must
    mock the seam, or they fail the gate. A script with no `*_test.py` is not
    caught by the gate, so write one for every seam.
  - A script that isn't typed or isn't lint-clean: under `full`, `machine create` runs ruff +
    pyrefly and rejects it. Annotate functions; keep imports used.
  - `list[record]` / `list[{...}]` types: unsupported. Append records to a
    file from a tool script and keep a counter in the blackboard (see above).
  - A `tool` script that exits non-zero or times out: its `output` is not
    written and the blackboard keeps its previous values. Exit 0 with empty or
    non-conforming stdout HALTS the machine: print one JSON value of the
    `output` variable's type on stdout and exit 0. stderr is free for
    diagnostics.
  - A `tool` script that writes outside `$AGENT6_MACHINE_DATA_DIR`: on
    `partial` a tool jail cannot create new top-level entries in a workspace
    that holds the bundle. Write to the data dir (or print to stdout).
  - A non-total `branch`: the last clause MUST be `{ else = true, goto = ... }`.

## Validity requirements (the file must pass `machine check`)
  - Every `on`/`goto`/`initial` target names an existing state.
  - Every state is reachable from `initial`.
  - Every `branch` is total (ends with `{ else = true, goto = ... }`).
  - Every reference resolves to a declared variable of a compatible type.
  - Every read of a var without a `default` follows a write on every path.
  - Every `output` names a var owned by the writing state kind; an agent
    state's is a record.
"""
