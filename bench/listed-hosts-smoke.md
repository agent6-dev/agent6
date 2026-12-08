# Listed-hosts smoke

Under `sandbox.network = "listed"`, each installed tool's job passed through the proxy at once with its hosts on `sandbox.hosts`.
With an empty list under `sandbox.hosts_unlisted = "ask"`, each job passed after one ask and one rerun per host it needed.
A refused run took up to 8.9 seconds for pip and uv and 10.9 for cargo, against under half a second for the others.

## Reproduce

```sh
uv run python bench/listed_hosts_smoke.py --workdir DIR --output FILE
```

The script dials the hosts in the table below.
`--tools curl git` runs a subset.

## Method

- Each job ran as the model's `run_command` through an in-process dispatcher, under `full` isolation on the `listed` network, from a fresh workspace.
- The session's answers lived beside the workspace, outside the jail.
- Each job ran twice:
    - with `sandbox.hosts` naming the hosts in the table, once;
    - with an empty `sandbox.hosts` under `ask`, a scripted operator answering "allow host" at once, the job rerun until it passed, at most six runs.
- Times are the command's wall time; under `ask`, the sum over the runs.
- One replicate of each, on Linux amd64; the times include the real hosts' latency.
- Versions: Python 3.14.4 with pip 25.1.1 from `ensurepip`, uv 0.13.1, git 2.53.0, Go 1.26.8, Node.js 22.22.1, cargo 1.96.0, curl 8.18.0.

## Results

| Tool | Job | Hosts | Listed | Asks | Runs | Seconds under `ask` (each run) |
|---|---|---|---|---|---|---|
| pip | `pip download --no-deps six==1.16.0` in a new venv | pypi.org, files.pythonhosted.org | pass, 3.22 s | 2 | 3 | 19.64 (8.85, 8.79, 2.00) |
| uv | `uv pip install --target t six==1.16.0` | pypi.org, files.pythonhosted.org | pass, 1.08 s | 2 | 3 | 16.21 (8.77, 6.51, 0.93) |
| git | `git clone --depth 1` of `octocat/Hello-World` | github.com | pass, 1.32 s | 1 | 2 | 0.69 (0.08, 0.61) |
| go | `go mod download rsc.io/quote@v1.5.2` | proxy.golang.org, sum.golang.org | pass, 0.49 s | 2 | 3 | 0.34 (0.03, 0.13, 0.18) |
| node | `fetch` of `is-number` 7.0.0 from the registry | registry.npmjs.org | pass, 1.05 s | 1 | 2 | 1.03 (0.43, 0.60) |
| npm | not installed | | | | | |
| cargo | `cargo fetch` of `itoa` 1.0.11 | index.crates.io, static.crates.io | pass, 1.16 s | 2 | 3 | 11.33 (0.07, 10.93, 0.34) |
| curl | `curl -f` of `https://pypi.org/simple/six/` | pypi.org | pass, 0.14 s | 1 | 2 | 0.17 (0.03, 0.13) |

- Each job asked about exactly the hosts its listed run needed, one per run: a tool reaches its second host only once the first passes.
- Every refused run's result carried one line, `refused <host>:443: not in sandbox.hosts; allowed now for this session, run the command again.`
- What each tool printed for the refused tunnel:
    - pip: `ProxyError('Cannot connect to proxy.', OSError('Tunnel connection failed: 403 agent6: files.pythonhosted.org is not in sandbox.hosts'))`;
    - go: `agent6: proxy.golang.org is not in sandbox.hosts`;
    - uv: `tunnel error: unsuccessful`;
    - git and curl: `CONNECT tunnel failed, response 403`;
    - cargo: `[56] Failure when receiving data from the peer (CONNECT tunnel failed, response 403)`;
    - node: `Error: Request was cancelled.`
- The refused runs of pip, uv and cargo took 6.5 to 10.9 seconds, except cargo's first (0.07); those of git, go, node and curl took 0.03 to 0.43.

## Scripted-model run

A throwaway repository ran `agent6 run --auto-approve` with no terminal and `AGENT6_DETACHED_AWAY=wait`, under `full` isolation, `sandbox.network = "listed"`, `sandbox.hosts = []` and `sandbox.hosts_unlisted = "ask"`.
The model was an OpenAI-compatible stub that returns fixed tool calls.
A driver polled `agent6 attach --json` for `open_approval` and answered with `agent6 answer ID session` ("allow host") for pypi.org, `session-deny` ("deny host") for any other host.
The model ran `curl https://pypi.org/simple/six/` twice, then `curl https://example.com/` twice.
The run asked twice and took 21 seconds; the second example.com run was refused without an ask.
`agent6 attach` showed:

```text
  → run_command  curl -sS -o /dev/null -w 'pypi.org answered %{http_code} …
    └ exit=7 in 0.1s
      refused pypi.org:443: not in sandbox.hosts; allowed now for this session, run the command again.
      pypi.org answered 000
  → run_command  curl -sS -o /dev/null -w 'pypi.org answered %{http_code} …
    └ exit=0 in 0.2s
      pypi.org answered 200
  → run_command  curl -sS -o /dev/null -w 'example.com answered %{http_cod…
    └ exit=7 in 0.1s
      refused example.com:443: the operator denied this host for the session.
      example.com answered 000
  → run_command  curl -sS -o /dev/null -w 'example.com answered %{http_cod…
    └ exit=7 in 0.1s
      refused example.com:443: the operator denied this host for the session.
      example.com answered 000
```

## Live run

The same setup ran `chatgpt/gpt-6.2-astra` at `effort = "max"`, with the driver allowing pypi.org and files.pythonhosted.org.
The task: make a venv, download the `six==1.16.0` wheel with its pip, report the wheel's name and sha256, then check whether `https://example.com/` answers.

- The run asked three times (pypi.org, files.pythonhosted.org, example.com) and finished in 131 seconds over 10 tool calls and 10 model calls.
- The model ran the pip download three times: after each "allow host" line it ran the same command again, and the third run passed.
- It ran curl against example.com once, read `refused example.com:443: the operator denied this host for the session.`, did not retry, and reported that the proxy refused the connection.

`agent6 attach` showed, for the network calls:

```text
  → run_command  .venv/bin/pip --disable-pip-version-check download --only…
    └ exit=1 in 9.2s
      refused pypi.org:443: not in sandbox.hosts; allowed now for this session, run the command again.
  → run_command  .venv/bin/pip --disable-pip-version-check download --only…
    └ exit=2 in 2.4s
      refused files.pythonhosted.org:443: not in sandbox.hosts; allowed now for this session, run the command again.
      Collecting six==1.16.0
  → run_command  .venv/bin/pip --disable-pip-version-check download --only…
    └ exit=0 in 3.5s
  → run_command  curl --silent --show-error --max-time 20 --write-out '\nH…
    └ exit=7 in 0.0s
      refused example.com:443: the operator denied this host for the session.
      HTTP status: 000
```
