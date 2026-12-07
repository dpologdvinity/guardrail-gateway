"""Every request shape is scanned and redactions are written back in place."""

from typing import Any

import pytest

from eval.fakes import expand
from gateway.engine import evaluate_items
from gateway.payload import LOCAL_ROUTABLE, UnsupportedRequest, canonical_role, extract
from gateway.policy import Policy

SSN = expand("{{fake:ssn}}")
KEY = expand("{{fake:aws_key}}")


def texts(data: dict[str, Any], call_type: str) -> list[tuple[str, str]]:
    return [(i.role, i.text) for i in extract(data, call_type).items]


def test_chat_content_parts_and_tool_call_arguments() -> None:
    data = {
        "messages": [
            {"role": "developer", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"name": "f", "arguments": '{"a": "b"}'}}],
            },
            {"role": "tool", "content": "result"},
        ]
    }
    assert texts(data, "acompletion") == [
        ("system", "sys"),
        ("user", "hi"),
        ("assistant", '{"a": "b"}'),
        ("tool", "result"),
    ]


def test_legacy_function_call_and_dict_arguments() -> None:
    data = {
        "messages": [
            {"role": "assistant", "function_call": {"name": "f", "arguments": "legacy"}},
            {"role": "assistant", "tool_calls": [{"function": {"arguments": {"k": "v"}}}]},
        ]
    }
    assert texts(data, "completion") == [("assistant", "legacy"), ("assistant", "v")]


def test_text_completion_prompt_string_list_and_token_ids() -> None:
    assert texts({"prompt": "a"}, "atext_completion") == [("user", "a")]
    assert texts({"prompt": ["a", "b", [1, 2], 3]}, "text_completion") == [
        ("user", "a"),
        ("user", "b"),
    ]
    with pytest.raises(UnsupportedRequest):
        extract({"prompt": [{"x": 1}]}, "text_completion")


def test_responses_api_instructions_input_and_items() -> None:
    data = {
        "instructions": "be nice",
        "input": [
            "plain",
            {"role": "user", "content": [{"type": "input_text", "text": "q"}]},
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "out"},
            {"type": "weird_item", "id": "skipme", "payload": "scan me"},
        ],
    }
    assert texts(data, "aresponses") == [
        ("system", "be nice"),
        ("user", "plain"),
        ("user", "q"),
        ("assistant", "{}"),
        ("tool", "out"),
        ("user", "scan me"),
    ]
    assert texts({"input": "just text"}, "responses") == [("user", "just text")]


def test_anthropic_system_and_content_blocks() -> None:
    data = {
        "system": [{"type": "text", "text": "top-level system"}],
        "messages": [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t", "name": "n", "input": {"q": "x"}}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t", "content": "tool says"},
                    {"type": "image", "source": {"data": "AAAA"}},
                ],
            },
        ],
    }
    assert texts(data, "anthropic_messages") == [
        ("system", "top-level system"),
        ("user", "hello"),
        ("assistant", "x"),
        ("tool", "tool says"),
    ]
    assert texts({"system": "s", "messages": []}, "aanthropic_messages") == [("system", "s")]


@pytest.mark.parametrize(
    ("call_type", "key"),
    [
        ("aembedding", "input"),
        ("amoderation", "input"),
        ("aimage_generation", "prompt"),
        ("aspeech", "input"),
    ],
)
def test_single_field_endpoints(call_type: str, key: str) -> None:
    assert texts({key: "t"}, call_type) == [("user", "t")]


@pytest.mark.parametrize(
    "call_type", ["atranscription", "arerank", "pass_through_endpoint", "call_mcp_tool", "nope"]
)
def test_unsupported_call_types_fail_closed(call_type: str) -> None:
    with pytest.raises(UnsupportedRequest, match="unsupported_call_type"):
        extract({"messages": []}, call_type)


@pytest.mark.parametrize(
    "data",
    [
        {"messages": "not a list"},
        {"messages": ["not an object"]},
        {"messages": [{"role": "user", "content": {"a": 1}}]},
        {"messages": [{"role": "user", "content": [1]}]},
    ],
)
def test_malformed_chat_bodies_are_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedRequest):
        extract(data, "acompletion")


def test_apply_writes_redactions_back_in_place(policy: Policy) -> None:
    data = {
        "instructions": f"key {KEY}",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": f"ssn {SSN}"}]}],
    }
    ex = extract(data, "aresponses")
    decision = evaluate_items(ex.items, policy)
    ex.apply(decision.texts)
    assert data["instructions"] == "key [REDACTED:aws_access_key]"
    assert data["input"][0]["content"][0]["text"] == "ssn [REDACTED:ssn]"  # type: ignore[index]


def test_apply_rejects_length_mismatch() -> None:
    ex = extract({"prompt": "a"}, "text_completion")
    with pytest.raises(ValueError, match="one-to-one"):
        ex.apply([])


def test_roles_are_canonicalised_and_unknown_roles_are_untrusted() -> None:
    assert canonical_role("developer") == "system"
    assert canonical_role("function") == "tool"
    assert canonical_role("mystery") == "user"
    assert canonical_role(None) == "user"


def test_local_routable_kinds() -> None:
    assert extract({"messages": []}, "acompletion").kind in LOCAL_ROUTABLE
    assert extract({"input": "x"}, "aembedding").kind not in LOCAL_ROUTABLE
