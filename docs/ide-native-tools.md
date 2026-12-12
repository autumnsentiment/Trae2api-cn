# IDE native tool calls

[Trae2api-cn #24](https://github.com/autumnsentiment/Trae2api-cn/issues/24)
reports incomplete arguments during parallel calls to `deepseek-v4.1-flash`
through IDE `llm_raw_chat` (`chat_v3`). The same provider call ID appears in
different inferred array positions, and one call first appears at the
accumulator with an argument fragment from the middle of a Windows path.

The issue's trace is at `ToolCallAccumulator.add`, after extraction and
filtering. It shows what reached the accumulator, not what was present in the
original SSE frame. Local reproductions show that treating every string as a
snapshot can discard distinct fragments with the same ID, including a short
fragment that happens to repeat the start of the JSON. They also show why
rejecting a nameless record before processing earlier records in its frame
can lose a valid continuation. Neither reproduction proves that the provider
sent the missing bytes in the reporter's session.

## Source and design

The Python implementation follows the
[Magpie Trae source reviewed at `d313224`](https://github.com/magpie-community/plugins/tree/d313224b01c471d1f9ccbccd63c16b7250383ae4/packages/trae).
Magpie's fix for [#2348](https://github.com/magpie-community/plugins/issues/2348)
addressed prefix-based fragment loss in
[`NativeCalls`](https://github.com/magpie-community/plugins/blob/3fc24f0c589aba66f5432d7f3b3e498ec6d58637/packages/trae/index.mjs)
and added [partitioned argument fixtures](https://github.com/magpie-community/plugins/blob/3fc24f0c589aba66f5432d7f3b3e498ec6d58637/packages/trae/pieces.test.mjs).
The relay follows the same principles without copying the plugin:

- A real provider ID identifies a call across array positions. An explicit
  upstream `index` can correlate ID-less records; a generated array position
  cannot. An unindexed tail needs one unambiguous open call. Process
  fragments in arrival order; grouping them by inferred position can reorder
  a single call's bytes.
- Preserve native fragments through extraction. Treat an argument string as
  a snapshot only when the frame or its contents support that interpretation.
  A short repeated prefix alone is not evidence of a replay.
- Consider a complete terminal snapshot for the same real ID before finalizing.
  Validate accumulated calls before exposing them to API clients; a complete
  snapshot can recover a missing prefix, but the relay must not guess it.
- The streaming and non-streaming translators share `_IdeTurn`. After the
  terminal frame, split stacked objects, suppress completed-history replays,
  check declared top-level required fields and apply `parallel_tool_calls`
  to logical invocations. A zero-argument tool can still return `{}`.

## Failure boundary

If an invocation cannot be reconstructed, report `InvalidNativeToolArguments`
without emitting a malformed tool call. A failed turn can already have
consumed upstream usage even if the client saw no chunks, so argument loss
does not make the turn safe to replay. Diagnostics should report structural
facts such as a missing prefix or ambiguous identity, never argument text
or file paths. Local fixtures verify relay behavior, not production status
or the provider's behavior on a live account.

Run the focused fixtures from the repository root:

```sh
python -m pytest -q tests/test_ide_native_assembly.py tests/test_native_tool_pieces.py tests/test_ide_native_tool_deltas.py tests/test_anthropic_tool_stream.py
```
