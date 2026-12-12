"""Argument partition invariance through the IDE wire parser (Magpie #2348)."""

import json
import unittest

from src import sse


def _piece(text, *, named=False, key="function_call", **identity):
    function = {"arguments": text}
    if named:
        function["name"] = "Read"
    return {**identity, key: function}


async def _calls(records, *, finish_hint=False):
    async def lines():
        for i, record in enumerate(records):
            frame = {"tool_calls": [record]}
            if finish_hint and i == len(records) - 1:
                frame["finish_reason"] = "tool_calls"
            yield "data: " + json.dumps(frame)
        yield "data: [DONE]"

    result = await sse.collect_nonstream_ide(lines(), "deepseek-v4.1-flash", fail_on_empty=True)
    return [
        (c["id"], c["function"]["arguments"]) for c in result["choices"][0]["message"]["tool_calls"]
    ]


class NativeToolPiecesTests(unittest.IsolatedAsyncioTestCase):
    async def test_partitioning_preserves_argument_bytes_without_array_indexes(self):
        text = json.dumps(
            {
                "path": "C:\\work\\" + "long directory\\" * 8 + "file.py",
                "nested": {"path": '***  ******\n"quoted" \\ end'},
                "offset": 30,
            }
        )
        for size in (1, 2, 3):
            for repeat_id in (False, True):
                with self.subTest(size=size, repeat_id=repeat_id):
                    records = [
                        _piece(
                            text[i : i + size],
                            named=i == 0,
                            **({"id": "read1"} if i == 0 or repeat_id else {}),
                        )
                        for i in range(0, len(text), size)
                    ]
                    self.assertEqual(await _calls(records), [("read1", text)])

    async def test_growing_and_stale_snapshots_interspersed_with_pieces(self):
        prefix = '{"path":"src/'
        records = [
            _piece(prefix, id="read1", named=True, key="function"),
            _piece(prefix + "tasks/", id="read1", key="function"),
            _piece(prefix, id="read1", key="function"),
            _piece('file.py","nested":', id="read1"),
            _piece('{"path":"inner"}', id="read1"),
            _piece("}", id="read1"),
        ]
        expected = '{"path":"src/tasks/file.py","nested":{"path":"inner"}}'
        self.assertEqual(await _calls(records), [("read1", expected)])

    async def test_new_real_id_cannot_claim_closed_anonymous_call_at_reused_index(self):
        old, new = '{"path":"old"}', '{"path":"new"}'
        calls = await _calls(
            [
                _piece(old, named=True, index=0),
                _piece(new, named=True, index=0, id="fresh"),
            ]
        )
        self.assertEqual([args for _, args in calls], [old, new])
        self.assertNotEqual(calls[0][0], "fresh")
        self.assertEqual(calls[1][0], "fresh")

    async def test_matching_finish_hint_snapshot_recovers_missing_prefix(self):
        full = '{"path":"src/tasks/file.py"}'
        for first in ('src/tasks/file.py"}', '{"path":'):
            with self.subTest(first=first):
                calls = await _calls(
                    [_piece(first, id="read1", named=True), _piece(full, id="read1")],
                    finish_hint=True,
                )
                self.assertEqual(calls, [("read1", full)])

    async def test_only_unfinished_call_can_learn_late_identity(self):
        for head, tail in (({}, {"id": "read1"}), ({"id": "read1"}, {"index": 2})):
            with self.subTest(head=head):
                calls = await _calls(
                    [_piece('{"path":', named=True, **head), _piece('"file.py"}', **tail)]
                )
                self.assertEqual(calls, [("read1", '{"path":"file.py"}')])

    async def test_stale_anonymous_index_does_not_produce_a_repaired_copy(self):
        full = '{"path":"one"}'
        for rest, expected in (
            ([], [full]),
            (['ne"}'], [full]),
            (['ther"}'], [full, '{"path":"other"}']),
        ):
            with self.subTest(rest=rest):
                calls = await _calls(
                    [_piece(p, index=0, named=True) for p in [full, '{"path":"o', *rest]]
                )
                self.assertEqual([args for _, args in calls], expected)

    async def test_empty_object_header_does_not_close_a_named_call(self):
        for head in ("{}", {}):
            with self.subTest(head=head):
                calls = await _calls(
                    [
                        _piece(head, id="read1", named=True),
                        _piece('{"path":', id="read1"),
                        _piece('"file.py"}', id="read1"),
                    ]
                )
                self.assertEqual(calls, [("read1", '{"path":"file.py"}')])
