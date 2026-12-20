# Anthropic Messages

`providers.<name>.server_compaction` selects who manages the message history on a supported model.
The default is `true` for `deployment = "direct"` without an explicit `base_url`.
Every other entry on this backend defaults to `false`.
`agent6 config show` prints the effective value and its origin.

The models with signed compaction are Claude Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus 5.5, Sonnet 5.5 and Haiku 5.5.
An unsupported model or `server_compaction = false` uses [agent6's own compaction](architecture.md#compaction).

**Clearing.** When the remaining tool results exceed `compaction.drop_at_chars` characters, agent6 asks the endpoint to clear the oldest eligible results.
It keeps sending the full history, and each request names how many of the newest tool uses stay whole.
The target is half the threshold, but protected results can keep the total higher.
The endpoint keeps all `ask_user` results, the two newest non-`ask_user` results and every unread result.
Each request repeats the same clearing instruction until the remaining results exceed the threshold again or the history restarts.
A step causes one cache miss from the first newly cleared result onward.
With `prompt_caching = true`, the cache marks move through the messages as they do under agent6's own compaction: the API does not count a moved mark as a change to the history.

**Summary.** With at least four messages, agent6 requests a summary when the context including the prefix exceeds `compaction.summarize_at_chars` characters or you send `/compact [focus]`.
An eligible wait can also trigger a summary.
After a restart, automatic summaries require 25% growth from the restart size, rounded down to whole characters.
The summary request has the same messages, system text and tools.
It has no clearing edit, so the summary writer reads the uncleared history.
Later requests start with the returned block, including its signature.
The worker's reply and any tool result follow the block without a rewrite.
A notice then repeats the task and pins.
If the endpoint returns no block, the journal records the reason and the helper gets one attempt at a local restart.

**Thinking.** On these models with thinking enabled, direct and Vertex requests ask the API to drop a thinking block whose prefix fails verification instead of refusing the request.
This also applies when agent6 compacts by itself.
An operator's own `extra_body.thinking.block_binding` is sent as written.
`/clear` drops thinking signed for the discarded history and warns in the log.
With `prefix_mismatch_behavior = "error"`, agent6 refuses the clear if the unread tool turn has signed thinking.
`agent6 sessions receipt ID` reports the most thinking blocks the endpoint dropped and the most tool results it cleared on one request.
The endpoint repeats both on every request, since each request carries the full history.

**Another route.** A session resumed on a model or backend without signed compaction carries the summary as a text notice in place of the block.
