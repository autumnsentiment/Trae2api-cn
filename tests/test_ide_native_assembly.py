"""Offline regressions for the IDE/SOLO native tool stream in issue #24."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

from src import cli_client, sse

_MODEL = "deepseek-v4.1-flash"
_TOOL = "read_file"
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": _TOOL,
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    }
]


class _LineResponse:
    def __init__(self, lines: list[str]):
        self.lines = lines

    def iter_lines(self):
        return iter(self.lines)


def _call(arguments: Any, *, index: int, call_id: str | None = None, named: bool = False) -> dict:
    function = {"arguments": arguments}
    if named:
        function["name"] = _TOOL
    call = {"index": index, "type": "function", "function_call": function}
    if call_id is not None:
        call["id"] = call_id
    return call


def _events(*outputs: list[dict], terminal_calls: list[dict] | None = None) -> list[str]:
    terminal = {"finish_reason": "tool_calls"}
    if terminal_calls is not None:
        terminal["tool_calls"] = terminal_calls
    events = [
        *[("output", {"tool_calls": calls}) for calls in outputs],
        ("token_usage", {"input_token": 3, "output_token": 5}),
        ("done", terminal),
    ]
    return _event_lines(*events)


def _event_lines(*events: tuple[str, dict]) -> list[str]:
    return [
        line
        for event, payload in events
        for line in (f"event: {event}", "data: " + json.dumps(payload), "")
    ]


class IdeNativeAssemblyTests(unittest.IsolatedAsyncioTestCase):
    async def _run(
        self,
        lines: list[str],
        *,
        stream: bool,
        chunks: list[str],
        parallel: bool = True,
        tool_choice: str | None = None,
        completed_tool_signatures: set[str] | None = None,
    ) -> dict:
        response = _LineResponse(lines)
        options = {
            "allowed_tools": _TOOLS,
            "parallel_tool_calls": parallel,
            "tool_choice": tool_choice,
            "completed_tool_signatures": completed_tool_signatures,
            "fail_on_empty": True,
        }
        if not stream:
            return await sse.collect_nonstream_ide(response, _MODEL, **options)
        async for chunk in sse.translate_ide_stream(response, _MODEL, **options):
            chunks.append(chunk)
        return {}

    def _stream_calls(self, chunks: list[str], *, finish_reason: str = "tool_calls") -> list[dict]:
        by_index: dict[int, dict] = {}
        starts: set[str] = set()
        finishes: list[str] = []
        self.assertEqual(chunks.count("data: [DONE]\n\n"), 1)
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        for chunk in chunks:
            if not chunk.startswith("data: ") or chunk == chunks[-1]:
                continue
            for choice in json.loads(chunk[6:])["choices"]:
                if choice["finish_reason"]:
                    finishes.append(choice["finish_reason"])
                for call in choice["delta"].get("tool_calls", []):
                    self.assertFalse(any(key.startswith("_") for key in call))
                    index = call["index"]
                    if "id" in call:
                        self.assertNotIn(index, by_index)
                        self.assertNotIn(call["id"], starts)
                        starts.add(call["id"])
                        by_index[index] = {
                            "id": call["id"],
                            "function": {"name": "", "arguments": ""},
                        }
                    for key, value in call["function"].items():
                        by_index[index]["function"][key] += value
        self.assertEqual(finishes, [finish_reason])
        return list(by_index.values())

    async def _assert_calls(
        self,
        lines: list[str],
        expected: list[tuple[str, dict]],
        *,
        parallel: bool = True,
        completed_tool_signatures: set[str] | None = None,
    ) -> None:
        for stream in (False, True):
            with self.subTest(stream=stream):
                chunks: list[str] = []
                result = await self._run(
                    lines,
                    stream=stream,
                    chunks=chunks,
                    parallel=parallel,
                    completed_tool_signatures=completed_tool_signatures,
                )
                if stream:
                    calls = self._stream_calls(chunks)
                else:
                    choice = result["choices"][0]
                    self.assertEqual(choice["finish_reason"], "tool_calls")
                    calls = choice["message"]["tool_calls"]
                self.assertEqual(
                    [(call["id"], json.loads(call["function"]["arguments"])) for call in calls],
                    expected,
                )
                self.assertTrue(all(call["function"]["name"] == _TOOL for call in calls))

    async def _assert_invalid(self, lines: list[str], *, secret: str | None = None) -> None:
        for stream in (False, True):
            with self.subTest(stream=stream):
                chunks: list[str] = []
                with (
                    patch.object(sse, "logger") as log,
                    self.assertRaises(sse.InvalidNativeToolArguments) as error,
                ):
                    await self._run(lines, stream=stream, chunks=chunks)
                self.assertFalse(error.exception.retryable)
                self.assertTrue(error.exception.observed_model_event)
                self.assertEqual(error.exception.usage["total_tokens"], 8)
                self.assertNotIn("data: [DONE]\n\n", chunks)
                for chunk in chunks:
                    if chunk.startswith("data: "):
                        for choice in json.loads(chunk[6:])["choices"]:
                            self.assertFalse(choice["delta"].get("tool_calls"))
                            self.assertIsNone(choice["finish_reason"])
                if secret:
                    self.assertNotIn(secret, str(error.exception))
                    self.assertNotIn(secret, repr(log.method_calls))

    async def test_parallel_same_frame_fragments_follow_call_ids_not_current_slots(self):
        events = _events(
            [
                _call('{"path":"alpha.txt","offset":', index=0, call_id="a", named=True),
                _call('{"path":', index=1, call_id="b", named=True),
                _call('{"path":', index=2, call_id="c", named=True),
                _call('"charlie.txt"}', index=2),
            ],
            [
                _call('"beta.txt"}', index=0, call_id="b"),
                _call("30", index=1, call_id="a", named=True),
                _call(',"limit":', index=1, call_id="a", named=True),
                _call("60", index=1, call_id="a", named=True),
                _call("}", index=1, call_id="a"),
            ],
        )
        await self._assert_calls(
            events,
            [
                ("a", {"path": "alpha.txt", "offset": 30, "limit": 60}),
                ("b", {"path": "beta.txt"}),
                ("c", {"path": "charlie.txt"}),
            ],
        )

    async def test_unindexed_parallel_windows_paths_can_move_between_slots(self):
        expected = [
            (
                f"call_0{n}",
                {
                    "path": "C:\\work\\" + "long project\\" * 8 + f"src\\{n}.py",
                    "limit": 60,
                    "offset": 30,
                },
            )
            for n in (1, 2, 3)
        ]
        for key in ("function", "function_call", "functionCall"):
            with self.subTest(shape=key):
                # There is no `index` on the wire. Each ID appears twice
                # per frame, and its array positions change across frames.
                pending = [json.dumps(args) for _, args in expected]
                frames = []
                named = set()
                while any(pending):
                    frame = []
                    for position in (1, 0, 1, 2, 2, 0):
                        slot = (position + len(frames)) % 3
                        text, pending[slot] = pending[slot][:7], pending[slot][7:]
                        fn = {"arguments": text}
                        if slot not in named:
                            fn["name"] = _TOOL
                            named.add(slot)
                        frame.append({"id": expected[slot][0], key: fn})
                    frames.append(frame)
                await self._assert_calls(_events(*frames), [expected[1], expected[0], expected[2]])

    async def test_complete_terminal_snapshot_recovers_prefix_for_matching_id(self):
        full = {"path": r"C:\demo\src\tasks\widget.py"}
        events = _events(
            [
                _call("src", index=0, call_id="lost-head", named=True),
                _call('{"path":"neighbor.txt"}', index=1, call_id="ready", named=True),
            ],
            [_call('/tasks/widget.py"}', index=1, call_id="lost-head")],
            terminal_calls=[
                _call({"path": "neighbor.txt"}, index=0, call_id="ready"),
                _call(full, index=1, call_id="lost-head"),
            ],
        )
        await self._assert_calls(events, [("lost-head", full), ("ready", {"path": "neighbor.txt"})])

    async def test_missing_prefix_does_not_leak_or_publish_partial_success(self):
        secret = "private-assembly-marker.txt"
        for terminal_calls in (None, [_call({"path": "slot-only.txt"}, index=1)]):
            with self.subTest(slot_only_snapshot=terminal_calls is not None):
                events = _events(
                    [
                        _call("src", index=0, call_id="lost-head", named=True),
                        _call('{"path":"neighbor.txt"}', index=1, call_id="ready", named=True),
                    ],
                    [_call(f'/{secret}"}}', index=1, call_id="lost-head")],
                    terminal_calls=terminal_calls,
                )
                await self._assert_invalid(events, secret=secret)

    async def test_same_frame_mirrors_do_not_hide_distinct_calls_or_repeat_pieces(self):
        head = _call('{"path":"', index=0, call_id="a", named=True)
        letter = _call("a", index=0, call_id="a")
        close = _call('"}', index=0, call_id="a")
        other = _call({"path": "b"}, index=1, call_id="b", named=True)
        frame = {
            "tool_calls": [head, letter, letter],
            "delta": {"tool_calls": [head, letter, letter, close]},
            "message": {"tool_calls": [other]},
        }
        await self._assert_calls(
            ["data: " + json.dumps(frame), "data: [DONE]"],
            [("a", {"path": "aa"}), ("b", {"path": "b"})],
        )

    async def test_ambiguous_continuation_never_uses_array_position(self):
        events = _events(
            [
                _call('{"path":"a', index=0, call_id="a", named=True),
                _call('{"path":"b', index=1, call_id="b", named=True),
            ],
            [{"function_call": {"arguments": '1.txt"}'}}],
        )
        await self._assert_invalid(events)

    async def test_terminal_object_delta_can_be_a_nested_value(self):
        events = _events(
            [_call('{"path":"file","child":', index=0, call_id="a", named=True)],
            terminal_calls=[_call('{"path":"inner"}', index=0, call_id="a")],
        )
        await self._assert_calls(events, [("a", {"path": "file", "child": {"path": "inner"}})])

    async def test_scalar_fragment_is_not_a_complete_call(self):
        events = _events(
            [_call("30", index=0, call_id="scalar-tail", named=True)],
            [_call("}", index=0, call_id="scalar-tail")],
        )
        await self._assert_invalid(events)

    async def test_missing_required_path_cannot_be_invented_from_sibling_or_schema(self):
        for piece in ("", "{}", '{"offset":30}', "[]", "null", '{"path":NaN}'):
            with self.subTest(piece=piece):
                await self._assert_invalid(
                    _events(
                        [
                            _call({"path": "other.txt"}, index=1, call_id="ok", named=True),
                            _call(piece, index=0, call_id="missing", named=True),
                        ]
                    )
                )

    async def test_serial_policy_keeps_fragments_of_first_call(self):
        events = _events(
            [
                _call('{"path":', index=0, call_id="kept", named=True),
                _call('{"path":', index=1, call_id="discarded", named=True),
                _call('"kept.txt"', index=0, call_id="kept"),
            ],
            [
                _call('"discarded.txt"}', index=1, call_id="discarded"),
                _call("}", index=0, call_id="kept"),
            ],
        )
        await self._assert_calls(events, [("kept", {"path": "kept.txt"})], parallel=False)

    async def test_fragmented_completed_replay_does_not_take_serial_slot(self):
        completed = cli_client.tool_call_signature(
            {"name": _TOOL, "arguments": {"path": "already.txt", "offset": 4}}
        )
        events = _events(
            [_call('{"offset": 4, "path":', index=0, call_id="replay", named=True)],
            [_call(' "already.txt"}', index=0, call_id="replay")],
            [_call('{"path":', index=0, call_id="fresh", named=True)],
            [_call('"fresh.txt"}', index=0, call_id="fresh")],
        )
        await self._assert_calls(
            events,
            [("fresh", {"path": "fresh.txt"})],
            parallel=False,
            completed_tool_signatures={completed},
        )

    async def test_disabled_tools_ignore_malformed_nameless_fragments(self):
        lines = _event_lines(
            (
                "output",
                {
                    "response": "Answer only.",
                    "tool_calls": [_call('orphan.txt"}', index=0, call_id="unknown")],
                },
            ),
            ("done", {"finish_reason": "tool_calls"}),
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                chunks: list[str] = []
                result = await self._run(lines, stream=stream, chunks=chunks, tool_choice="none")
                if stream:
                    self.assertEqual(self._stream_calls(chunks, finish_reason="stop"), [])
                    content = "".join(
                        choice["delta"].get("content") or ""
                        for chunk in chunks
                        if chunk.startswith("data: ") and chunk != chunks[-1]
                        for choice in json.loads(chunk[6:])["choices"]
                    )
                else:
                    choice = result["choices"][0]
                    self.assertEqual(choice["finish_reason"], "stop")
                    self.assertFalse(choice["message"].get("tool_calls"))
                    content = choice["message"]["content"]
                self.assertEqual(content, "Answer only.")

    async def test_intermediate_finish_reason_does_not_end_the_stream(self):
        lines = _event_lines(
            (
                "output",
                {"tool_calls": [_call('{"path":', index=0, call_id="continued", named=True)]},
            ),
            ("output", {"finish_reason": "tool_calls"}),
            (
                "output",
                {
                    "tool_calls": [
                        _call('"later.txt"}', index=0, call_id="continued"),
                        _call('{"path":"also.txt"}', index=1, call_id="also", named=True),
                    ]
                },
            ),
            ("done", {"finish_reason": "tool_calls"}),
        )
        await self._assert_calls(
            lines, [("continued", {"path": "later.txt"}), ("also", {"path": "also.txt"})]
        )

    async def test_terminal_replays_are_per_id_even_for_identical_arguments(self):
        arguments = {"path": "same.txt", "limit": 5}
        events = _events(
            [
                _call(json.dumps(arguments), index=0, call_id="first", named=True),
                _call(json.dumps(arguments), index=1, call_id="second", named=True),
            ],
            terminal_calls=[
                _call({"limit": 5, "path": "same.txt"}, index=0, call_id="second"),
                _call(arguments, index=1, call_id="first"),
            ],
        )
        await self._assert_calls(events, [("first", arguments), ("second", arguments)])

    async def test_multiline_sse_frames_coexist_with_adjacent_legacy_records(self):
        head = _call('{"path":', index=0, call_id="mixed", named=True)
        path = {"tool_calls": [_call('"mixed.txt"', index=0, call_id="mixed")]}
        close = {"tool_calls": [_call("}", index=0, call_id="mixed")]}
        lines = [
            ": heartbeat",
            "event: output",
            "data: {",
            'data:   "tool_calls": [',
            "data: " + json.dumps(head),
            "data:   ]}",
            "",
            "data: " + json.dumps({"event": "output", **path}),
            "data: " + json.dumps(close),
            "event: token_usage",
            'data: {"input_token":3,"output_token":5}',
            "event: done",
            'data: {"finish_reason":',
            'data: "tool_calls"}',
            "",
        ]
        await self._assert_calls(lines, [("mixed", {"path": "mixed.txt"})])

    async def test_valid_nested_object_and_repeated_opening_are_argument_pieces(self):
        # A fragment that happens to be complete JSON is not a full call, and
        # the opening of a nested object can repeat the opening of the top level.
        fragments = (
            '{"',
            'path":"nested.txt","outer":[',
            '{"',
            'inner":',
            '{"path":"child.txt"}',
            "}]}",
        )
        events = _events(
            *[[_call(piece, index=0, call_id="nested", named=True)] for piece in fragments]
        )
        await self._assert_calls(
            events,
            [("nested", {"path": "nested.txt", "outer": [{"inner": {"path": "child.txt"}}]})],
        )


if __name__ == "__main__":
    unittest.main()
