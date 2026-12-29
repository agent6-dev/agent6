# Providers

## Connect and sign in

Run `agent6 connect NAME` with a [template](config.md#provider-templates) such as `ollama` or a custom provider name.
See [request headers](config.md#request-headers) for extra fields.

The model list can report the context window as `context_length`, `meta.n_ctx` or `max_model_len`.
`agent6 connect ollama` sets up the provider whose model-list refresh also asks `/api/ps` for loaded models' context windows.

| Credential | What to do |
|---|---|
| Custom HTTP endpoint | Choose `key` (default), [configure `oauth`](config.md#configured-oauth) or choose `none` to remove the saved key but not the key from `api_key_env`. |
| Configured issuer or ChatGPT | `agent6 connect NAME` saves a sign-in bound to the provider settings. |
| Short-lived bearer | Set `token_command` to a command that prints the token, such as `["az", "account", "get-access-token", "--query", "accessToken", "-o", "tsv"]`. |
| Anthropic Console (API billing, untested with a live account) | Run `ant auth login`, then `agent6 connect ant` to see the command and destination hosts. |

For ChatGPT or a configured issuer, `--flow browser|device|paste` overrides `auto`.

`agent6 connect --status [NAME]` shows local credential state and a free live check, refreshing expired tokens when possible.

| Entry | Also shows |
|---|---|
| Bound sign-in | Account and access-token expiry when available |
| Verified ChatGPT account | Percent used and reset time for the plan window that limits the account |
| No `NAME` | Sign-in state and a live tool listing check in `mcp.<name>` for each [URL server with a stored sign-in](mcp.md#sign-in-to-a-server) and no `token_env` |

`--status` exits 0 even if a check fails, 2 for unreadable config or `secrets.toml` or an unknown provider.

`agent6 connect NAME --logout` removes saved credentials and keeps the provider settings.
agent6 tries revocation only if the sign-in still matches those settings and the issuer offers a revocation endpoint.

## Subscriptions

agent6 records $0 per call on both plans.
Cap the account's observed usage in percentage points with [`budget.max_plan_points`](config.md#budget) or `--max-plan-points` for one run.
By default, agent6 stops at the next [budget check](config.md#budget) if the plan reports that continuing would cost extra (`budget.allow_plan_overage = false`).

| Plan | Past the included window | What counts toward `budget.max_usd` |
|---|---|---|
| ChatGPT | Purchased credits (auto top-up can buy more) | Observed drops in the credit balance |
| Claude Code | Extra usage | Nothing, as the binary reports no balance |

### ChatGPT subscription

```sh
agent6 connect chatgpt      # Plus, Pro or Business via Codex Responses
agent6 model default chatgpt/gpt-5.6-sol
```

On a terminal, `auto` uses a browser if available or a device code otherwise.
Without a terminal, `auto` uses paste.
Choose whether OpenAI trains on these conversations in ChatGPT under Settings > Data controls > Improve the model for everyone.

### Claude Code subscription

```sh
claude auth login           # Pro or Max
agent6 connect claude       # check the sign-in
agent6 model default claude/claude-sonnet-5-6
```

- Use the full model id so agent6 knows the context window for compaction.
- The [installed binary](security.md#known-limitations) supplies the model and reports 5-hour and 7-day usage windows.
  agent6 runs the tools, jail, approvals and verify gate.
- At the output limit, agent6 stops the binary and starts a new process on the next call.
- Sign out with `claude auth logout`.
  agent6 stores no Claude Code credentials and refuses `agent6 connect claude --logout`.

## Responses API endpoint

`agent6 connect openai` uses `https://api.openai.com/v1`.
For `backend = "responses"`, set `base_url` and use `deployment = "direct"`.
agent6 appends `/responses` and sends `store = false`.
Use a key, `token_command` or [OAuth](config.md#configured-oauth).

agent6 ignores `compaction.summary_max_tokens` here.
Only `providers.<name>.extra_body.max_output_tokens` caps output, on every call.

| Backend | When [`stream_block_idle_timeout_s`](config.md#providersname) applies |
|---|---|
| `chatgpt`, `responses` | During a reasoning item (including gaps between summary parts) or tool arguments |
| `openai` (Chat Completions) | From the first reasoning or tool-call update until visible text or the end of the choice |

## Vertex and Azure

```toml
# Gemini on Vertex
[providers.vertex-gemini]
backend = "openai"
deployment = "vertex"
base_url = "https://LOCATION-aiplatform.googleapis.com/v1/projects/PROJ/locations/LOCATION/endpoints/openapi"
token_command = ["gcloud", "auth", "print-access-token"]

# Claude on Vertex: model in the URL, anthropic_version in the body
[providers.vertex-claude]
backend = "anthropic"
deployment = "vertex"
base_url = "https://LOCATION-aiplatform.googleapis.com/v1/projects/PROJ/locations/LOCATION/publishers/anthropic/models"
token_command = ["gcloud", "auth", "print-access-token"]

# Azure OpenAI: use the deployment name as model id and supply api-version
[providers.azure]
backend = "openai"
deployment = "azure"
base_url = "https://RESOURCE.openai.azure.com"
api_key_env = "AZURE_OPENAI_API_KEY"
extra_query = { "api-version" = "2024-06-01" }
```

## AWS Bedrock

Choose a [Bedrock Runtime](https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html) template and replace `{region}` in the URL with your AWS Region.
These examples follow AWS's documentation (untested with an AWS account).

| API | Command | Example `models.default.model` |
|---|---|---|
| Messages | `agent6 connect bedrock-claude --no-verify` | `bedrock-claude/us.anthropic.claude-opus-5-5` |
| Chat Completions | `agent6 connect bedrock-openai --no-verify` | `bedrock-openai/openai.gpt-oss-120b-1:0` |
| [Responses](#responses-api-endpoint) | In `[providers.bedrock-openai]`, change `backend` to `"responses"` | `bedrock-openai/us.openai.gpt-5.6-sol` |

Enter a [Bedrock API key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html) or leave the prompt blank to use `AWS_BEARER_TOKEN_BEDROCK` if set.
The IAM principal needs inference permission.
agent6 does not sign requests with SigV4.

**Retention.** In AWS, set [data retention](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html) to `none` per Region on the account or project.
A project can override the account setting.
`none` blocks models that require more retention, such as Claude Fable 5.
Under `default`, `store = false` on Responses does not guarantee zero retention.

**Service tiers.** For gpt-oss-120b on `openai`, Bedrock supports [`service_tier`](config.md#providersname) values `flex` and `priority` but does not list `auto`.
[Flex can take longer than Standard](https://aws.amazon.com/bedrock/service-tiers/).
Raising `http_timeout_s` does not extend the first content timeout, `stream_first_token_timeout_s`.

**Limits.** Runtime lacks `GET /models` for key verification and completion.
Only Mantle offers that list and Responses for gpt-oss.
The default [`price_list_fallback`](config.md#providersname) gives no token prices for these entries.
agent6 supports neither Converse nor InvokeModel.

## OpenRouter routing

OpenRouter can change routes between calls and miss the prompt cache.
Set a [routing preference](https://openrouter.ai/docs/features/provider-routing) and check `cache_r` in the cost summary.

```toml
[providers.openrouter]
backend = "openai"
base_url = "https://openrouter.ai/api/v1"
extra_body = { provider = { sort = "throughput" } }  # prefer fast backends
```

## Anthropic Messages

Claude Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus 5.5 and 5.6, Sonnet 5.5 and Haiku 5.5 support signed compaction.
Other models and routes with [`server_compaction = false`](config.md#providersname) use [agent6's own compaction](architecture.md#compaction).

If the endpoint returns no summary block, the journal records why.
The helper gets at most one attempt at a local summary.
`agent6 sessions receipt ID` shows the most thinking blocks the endpoint dropped and the most tool results it cleared on one request.
