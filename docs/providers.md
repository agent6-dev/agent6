# Providers

## Connect and sign in

`agent6 connect --status [NAME]` lists the configured providers' local credential state and a free live check, with the account and access-token expiry for bound sign-ins.
A ChatGPT sign-in adds the account's plan reading: the binding window's used percent and when it resets.
It refreshes an expired access token as a run does, spends nothing, and exits 0 even for a refusal; an unreadable config or `secrets.toml`, or a named provider that is not configured, exits 2.
With no name, a row `mcp.<name>` follows for each `url` MCP server with a stored sign-in: its state, and the check `agent6 check mcp` makes.

For a custom HTTP endpoint, choose `key` (the default), `oauth` to [configure a sign-in](config.md#configured-oauth), or `none` to send no credential: it removes the saved key, but not one from `api_key_env`.
With a `[providers.<name>.oauth]` table, `agent6 connect <name>` signs in at that issuer and stores the grant, bound to the entry's settings.
`--flow browser|device|paste` picks the way in (default `auto`), including for `agent6 connect chatgpt`.

`--logout` attempts revocation only for a bound grant at its issuer's revocation endpoint and removes it locally either way.
Rebound grants are removed locally only; the provider configuration stays.

For endpoints authenticated by a refreshed bearer rather than a static key (Vertex OAuth, OIDC/STS gateways): point `token_command` at anything that prints a current token, e.g. `["gcloud", "auth", "print-access-token"]` or `["az", "account", "get-access-token", "--query", "accessToken", "-o", "tsv"]`.

For a Console token, run `ant auth login` first.
`agent6 connect ant` shows the command and each host that will receive the token.
This is Console API billing, not Claude Code subscription access.
This setup has not been tested against a live account.

## Vertex and Azure

```toml
# Gemini on Vertex (OpenAI-compatible endpoint)
[providers.vertex-gemini]
backend = "openai"
deployment = "vertex"
base_url = "https://LOCATION-aiplatform.googleapis.com/v1/projects/PROJ/locations/LOCATION/endpoints/openapi"
token_command = ["gcloud", "auth", "print-access-token"]

# Claude on Vertex (model in the URL, anthropic_version in the body: handled
# by deployment = "vertex")
[providers.vertex-claude]
backend = "anthropic"
deployment = "vertex"
base_url = "https://LOCATION-aiplatform.googleapis.com/v1/projects/PROJ/locations/LOCATION/publishers/anthropic/models"
token_command = ["gcloud", "auth", "print-access-token"]

# Azure OpenAI (the model id is the deployment name; api-version required)
[providers.azure]
backend = "openai"
deployment = "azure"
base_url = "https://RESOURCE.openai.azure.com"
api_key_env = "AZURE_OPENAI_API_KEY"
extra_query = { "api-version" = "2024-06-01" }
```

## AWS Bedrock

Add one [Bedrock Runtime](https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html) example to your [global config](config.md#where-config-lives).
Replace `REGION` with your AWS Region.
These examples follow AWS's documentation and have not been tested against an AWS account.

**Claude (Messages)**

```toml
[providers.bedrock-claude]
backend = "anthropic"
base_url = "https://bedrock-runtime.REGION.amazonaws.com/anthropic/v1"
api_key_env = "AWS_BEARER_TOKEN_BEDROCK"

[models.default]
model = "bedrock-claude/us.anthropic.claude-opus-5-5"
```

**OpenAI format (Chat Completions)**

```toml
[providers.bedrock-openai]
backend = "openai"
base_url = "https://bedrock-runtime.REGION.amazonaws.com/openai/v1"
api_key_env = "AWS_BEARER_TOKEN_BEDROCK"

[models.default]
model = "bedrock-openai/openai.gpt-oss-120b-1:0"
```

For GPT on the [Responses API](#responses-api-endpoint), use `backend = "responses"` and `model = "bedrock-openai/us.openai.gpt-5.6-sol"` instead.
Bedrock offers Responses for gpt-oss only on Mantle.

**Authentication.** Set `AWS_BEARER_TOKEN_BEDROCK` to a [Bedrock API key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html).
The IAM principal still needs inference permission.
agent6 does not sign requests with SigV4.

`agent6 connect bedrock-claude --no-verify` or `agent6 connect bedrock-openai --no-verify` shows the base URL with `{region}`, takes the URL with your Region, writes the matching provider entry above and asks for the key (blank uses `AWS_BEARER_TOKEN_BEDROCK`).
Only Mantle offers `GET /models`.
Runtime has no model list for key verification or completion.

**Retention.** Set [data retention](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html) to `none` once per Region on the AWS account or project, outside agent6.
A project's setting can override the account's.
`none` blocks models that require more retention, such as Claude Fable 5.
Under retention mode `default`, agent6's [`store = false` on Responses](#responses-api-endpoint) does not guarantee zero retention.

**Service tiers.** For gpt-oss-120b, the `openai` entry supports `flex` and `priority` through [`service_tier`](config.md#providersname).
Bedrock does not list the `service_tier` value `auto`.
Flex [may take longer than Standard](https://aws.amazon.com/bedrock/service-tiers/).
Raising [`http_timeout_s`](config.md#providersname) does not extend [`stream_first_token_timeout_s`](config.md#providersname), the wait for a reply's first content.

**Limits.** With the default [`price_list_fallback`](config.md#budget), agent6 has no token prices for these entries.
agent6 has no backend for Converse or InvokeModel.

## Responses API endpoint

The Responses API on an endpoint the operator names: `/responses` is appended to `base_url`, which has no vendor default, and `direct` is the only deployment.
`agent6 connect openai` writes this backend with `base_url = "https://api.openai.com/v1"`.
A key (`agent6 connect <name>`), a `token_command` or a configured [`oauth`](config.md#configured-oauth) issuer authenticates it.

agent6 sends neither `compaction.summary_max_tokens` nor any other output cap of its own here: if set, `providers.<name>.extra_body.max_output_tokens` caps every call for that entry.

`responses` and `chatgpt` use `stream_block_idle_timeout_s` while reasoning or receiving tool arguments.
Chat Completions (`openai`) has no block markers: the first reasoning or tool-call delta starts the block, and visible text or the end of the choice closes it.

## ChatGPT subscription

Uses a ChatGPT plan (Plus/Pro/Business) instead of an API key, over the Codex Responses backend.

```bash
agent6 connect chatgpt      # browser sign-in (device code, then paste, when headless)
agent6 model default chatgpt/gpt-5.6-sol
```

- Past the included window, calls draw on purchased credits (real money; auto top-up can buy more).
- Whether these conversations train OpenAI's models follows the ChatGPT account's own data controls (Settings > Data controls > "Improve the model for everyone"); agent6 cannot change that setting.
- Calls are plan-metered: every response carries the account's rate-limit windows.
  `[budget].max_plan_points` caps the plan movement observed during one run (`--max-plan-points` per run).
  Each call records $0 in call costs, but an observed decline in purchased credits counts toward `[budget].max_usd`.

## Claude Code subscription

Runs model calls inside the installed, signed-in Claude Code binary: a Claude subscription (Pro/Max) instead of an API key.

```bash
claude auth login                        # once, in Claude Code itself
agent6 connect claude                    # writes [providers.claude], checks the sign-in
agent6 model default claude/claude-sonnet-5-6
```

- agent6's own loop, tools, jail, verify gate, and approvals drive the run; the binary supplies the model.
  Managed settings still apply.
- When a reply reaches the output limit, agent6 ends the process rather than let the binary continue on its own.
  agent6 handles the cut reply as on every other route and starts a new process on the next call.
- Spend is plan-metered: every round reports the account's 5-hour and 7-day windows.
  `[budget].max_plan_points` caps the plan movement observed during one run (`--max-plan-points` per run).
  Dollar figures stay an authoritative $0; the binary's own list-price estimate is not recorded.
  Extra usage past the included window does not count toward `[budget].max_usd`: the binary reports no credit balance.
- Use a full model id (`claude-sonnet-5-6`, not `sonnet`) so the context window is known for compaction sizing.
- `agent6 connect claude --logout` is refused: agent6 stores no Claude Code credentials; `claude auth logout` signs out.

## Anthropic Messages

The models with signed compaction are Claude Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus 5.5 and 5.6, Sonnet 5.5 and Haiku 5.5.
An unsupported model or `server_compaction = false` uses [agent6's own compaction](architecture.md#compaction).

**Clearing.** When the remaining tool results exceed [`compaction.drop_at_chars`](config.md#compaction) characters, agent6 asks the endpoint to clear the oldest eligible results.
Clearing more results causes one cache miss from the first newly cleared result onward.

**Summary.** With at least four messages, agent6 requests a summary when the context including the prefix exceeds `compaction.summarize_at_chars` characters or you send `/compact [focus]`.
If the endpoint returns no block, the journal records the reason and the helper gets one attempt at a local restart.
Anthropic advises at least 16,000 output tokens for a summary on Opus 5.6 (64,000 at `xhigh` or `max` effort), so agent6 raises a smaller `compaction.summary_max_tokens` there.

**Thinking.** If the API rejects a change to the text before a signed thinking block, agent6 uses `prefix_mismatch_behavior = "drop_block"` for the retry and later requests to that model in the same conversation until the execution ends.
This also applies when agent6 compacts by itself.
A worker turn may use the model's listed output limit (128,000 tokens on current models) or 32,000 tokens if the provider lists no limit, unless `providers.<name>.extra_body.max_tokens` overrides it.
agent6 sends `providers.<name>.extra_body.thinking.block_binding.prefix_mismatch_behavior` as you set it.
`/clear` drops thinking signed for the discarded history and warns in the log.
With `prefix_mismatch_behavior = "error"`, agent6 refuses the clear if the unread tool turn has signed thinking.
`agent6 sessions receipt ID` reports the most thinking blocks the endpoint dropped and the most tool results it cleared on one request.

**Another route.** A session resumed on a model or backend without signed compaction carries the summary as a text notice in place of the block.

## OpenRouter routing

OpenRouter's default routing is not deterministic, so prompt caching may or may not engage call-to-call.
Pin it with `extra_body.provider` ([routing docs](https://openrouter.ai/docs/features/provider-routing)):

```toml
[providers.openrouter]
backend = "openai"
base_url = "https://openrouter.ai/api/v1"
extra_body = { provider = { sort = "throughput" } }  # prefer fast backends
```

Watch `cache_r` in the cost summary to confirm caching engages.
