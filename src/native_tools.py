"""Assemble IDE tool arguments before either public response format sees them."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

_FIRST_KEY = re.compile(r'^\s*\{\s*("(?:\\.|[^"\\])*")\s*:')
_CLOSERS = {"{": "}", "[": "]"}


def _reject_constant(value: str):
    raise ValueError("Non-JSON numeric constant")


_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def _object(text: str) -> dict | None:
    if not text.lstrip().startswith("{") or not text.rstrip().endswith("}"):
        return None
    try:
        return _DECODER.decode(text)
    except (ValueError, RecursionError):
        return None


def _first_key(text: str) -> str:
    match = _FIRST_KEY.match(text)
    return match[1] if match else ""


def _same_object(left: dict | None, right: dict | None) -> bool:
    # Python dict equality treats True and 1 as the same argument.
    return (
        left is not None
        and right is not None
        and (json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True))
    )


def _could_be_one_object(text: str) -> bool:
    """Distinguish a nested value fragment from a replacement object."""
    if not text.lstrip().startswith("{"):
        return False
    try:
        _DECODER.decode(text)
        return True
    except json.JSONDecodeError as exc:
        tail = text[exc.pos :]
        return (
            not tail.strip()
            or exc.msg.startswith("Unterminated string")
            or (
                exc.msg == "Expecting value"
                and any(literal.startswith(tail) for literal in ("true", "false", "null", "-"))
            )
        )
    except (ValueError, RecursionError):
        return False


def argument_objects(text: str) -> list[str]:
    """Validate an object, or unstack the legacy stream of concatenated objects."""
    if not text.strip():
        return ["{}"]
    if _object(text) is not None:
        return [text]
    parts = []
    pos = 0
    try:
        while pos < len(text):
            while pos < len(text) and text[pos] in " \t\r\n":
                pos += 1
            if pos == len(text):
                break
            if text[pos] != "{":
                return []
            _, end = _DECODER.raw_decode(text, pos)
            parts.append(text[pos:end])
            pos = end
    except (ValueError, RecursionError):
        return []
    return parts


def repair_tail(text: str) -> str:
    """Keep the legacy closing-delimiter repair; never fill in missing input."""
    if not text.lstrip().startswith("{"):
        return text
    closers = []
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char in _CLOSERS:
            closers.append(_CLOSERS[char])
        elif char in "}]":
            if not closers or closers.pop() != char:
                return text
        elif char == '"':
            in_string = True
    if escaped:
        return text
    fixed = text + ('"' if in_string else "") + "".join(reversed(closers))
    return fixed if _object(fixed) is not None else text


@dataclass
class _Call:
    public_id: str
    upstream_id: str
    index: int | None
    scope: tuple[str, str]
    name: str = ""
    pieces: list[str] = field(default_factory=list)
    value: dict | None = None
    conflicted: bool = False
    replay_of: "_Call | None" = None

    @property
    def arguments(self) -> str:
        return "".join(self.pieces)

    def in_scope(self, scope: tuple[str, str]) -> bool:
        return all(not a or not b or a == b for a, b in zip(self.scope, scope))

    def merge(
        self,
        piece: str,
        value: dict | None,
        *,
        mode: str,
        same_id: bool,
        terminal: bool,
        finish_hint: bool,
    ):
        if not piece:
            return
        if self.value == {} and piece.lstrip().startswith("{"):
            # Some initial name/id records use {} instead of an empty string.
            self.pieces.clear()
        if not self.pieces:
            self.pieces.append(piece)
            self.value = value
            return
        if self.value is not None:
            # A conflicting replay does not start another invocation.
            if terminal and same_id and value and not _same_object(value, self.value):
                self.pieces = [piece]
                self.value = value
            return
        if piece.lstrip().startswith("{"):
            previous = self.arguments
            key = _first_key(piece)
            same_key = bool(key and key == _first_key(previous))
            # A native delta may itself be a complete nested value. Only
            # replace disjoint bytes on evidence from the very same call.
            grows = piece != previous and piece.startswith(previous)
            rewinds = same_key and previous.startswith(piece)
            resend = (
                same_id
                and bool(value)
                and (terminal or finish_hint or same_key or mode == "snapshot")
            )
            if grows or rewinds or resend:
                cumulative = mode != "delta" and (grows or rewinds)
                finished_prefix = same_id and grows and bool(value) and (terminal or finish_hint)
                if (
                    cumulative
                    or finished_prefix
                    or mode == "snapshot"
                    or not _could_be_one_object(previous + piece)
                ):
                    if not rewinds:
                        self.pieces = [piece]
                        self.value = value
                    return
        self.pieces.append(piece)
        if piece.rstrip().endswith("}"):
            self.value = _object(self.arguments)


class NativeToolCalls:
    """Correlate fragments by upstream id before consulting explicit indexes."""

    def __init__(self):
        self._calls: list[_Call] = []
        self._by_id: dict[str, list[_Call]] = {}
        # This includes filtered and unresolved records for replay protection.
        self.has_calls = False

    def add(self, records: list[dict], *, terminal: bool = False, finish_hint: bool = False):
        for record in records:
            self._add(record, terminal=terminal, finish_hint=finish_hint)

    def _match(
        self,
        upstream_id: str,
        index: int | None,
        scope: tuple[str, str],
        name: str,
        value: dict | None,
    ) -> list[_Call]:
        """A real ID is authoritative. Never choose between two live candidates."""
        if upstream_id:
            matches = [call for call in self._by_id.get(upstream_id, ()) if call.in_scope(scope)]
            if matches:
                exact = [call for call in matches if call.scope == scope]
                return exact or matches
        compatible = [
            call
            for call in self._calls
            if call.in_scope(scope)
            and not (upstream_id and call.upstream_id)
            and (not name or not call.name or name == call.name)
        ]
        if index is not None:
            indexed = [call for call in compatible if call.index == index]
            if indexed or name:
                compatible = indexed
            else:
                # An index can appear for the first time on a nameless tail.
                compatible = [call for call in compatible if call.index is None]
        elif upstream_id:
            if name:
                return []
            compatible = [call for call in compatible if call.index is None]
        active = [call for call in compatible if call.value is None]
        if active:
            return active
        if not name and not upstream_id:
            headers = [call for call in compatible if call.value == {}]
            if headers:
                return headers
        if value is not None:
            return [call for call in compatible if _same_object(call.value, value)]
        return []

    def _add(self, record: dict, *, terminal: bool, finish_hint: bool):
        function = record["function"]
        name = function["name"]
        piece = function["arguments"]
        if not (name or piece or record.get("_explicit_id") or record.get("_explicit_index")):
            return
        self.has_calls = True
        upstream_id = (
            str(record.get("_upstream_tool_call_id") or record["id"])
            if record.get("_explicit_id")
            else ""
        )
        index = record.get("index")
        if type(index) is not int or index < 0 or not record.get("_explicit_index"):
            index = None
        scope = (
            str(record.get("_event_session_id") or ""),
            str(record.get("_plan_item_id") or ""),
        )
        value = _object(piece)
        matches = self._match(upstream_id, index, scope, name, value)
        call = matches[0] if len(matches) == 1 else None
        same_id = bool(call and upstream_id and call.upstream_id == upstream_id)
        if call is None:
            ambiguous = len(matches) > 1
            if not ambiguous and piece.strip() in {"}", "]"}:
                return
            call = _Call(str(record["id"]), upstream_id, index, scope, name=name)
            # Ambiguous continuations have their own invalid candidate. Do
            # not donate their bytes to whichever invocation occupied a slot.
            call.conflicted = ambiguous
            if not upstream_id and not ambiguous and piece and value is None:
                # An earlier snapshot can reappear after an indexed call has
                # closed. Keep it tentatively: the next piece can still prove
                # this was the start of a distinct call on a reused index.
                call.replay_of = next(
                    (
                        old
                        for old in reversed(self._calls)
                        if old.index == index
                        and old.in_scope(scope)
                        and old.value is not None
                        and (not name or name == old.name)
                        and old.arguments.startswith(piece)
                    ),
                    None,
                )
            self._calls.append(call)
            if upstream_id and not call.conflicted:
                self._by_id.setdefault(upstream_id, []).append(call)
        elif name and call.name and name != call.name:
            if same_id and call.value is None and name.startswith(call.name):
                call.name = name
            elif same_id and call.name.startswith(name):
                name = call.name
            else:
                call.conflicted = True
                return

        if upstream_id and not call.upstream_id:
            call.upstream_id = call.public_id = upstream_id
            self._by_id.setdefault(upstream_id, []).append(call)
        if index is not None:
            call.index = index
        call.scope = tuple(a or b for a, b in zip(call.scope, scope))
        if name:
            call.name = name
        call.merge(
            piece,
            value,
            mode=record.get("_arguments_mode", ""),
            same_id=same_id,
            terminal=terminal,
            finish_hint=finish_hint,
        )

    def candidates(self) -> Iterator[tuple[dict, bool]]:
        """Project to public call shape; arguments still require validation."""
        for call in self._calls:
            arguments = call.arguments
            if not (call.name or arguments.strip() or call.conflicted):
                continue
            if (
                not call.upstream_id
                and call.replay_of
                and not call.conflicted
                and (
                    call.replay_of.arguments.startswith(arguments)
                    or _same_object(call.replay_of.value, call.value)
                )
            ):
                continue
            yield (
                {
                    "id": call.public_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": arguments},
                },
                call.conflicted,
            )
