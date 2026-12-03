import json
from importlib.util import find_spec
from typing import Any

import pytest
from openeval.validate import validate_suite

from google_adk_openeval_adapter import from_openeval, to_openeval


@pytest.fixture
def eval_set() -> dict[str, Any]:
    return {
        "eval_set_id": "weather",
        "name": "Weather assistant",
        "eval_cases": [
            {
                "eval_id": "forecast",
                "session_input": {
                    "app_name": "weather",
                    "user_id": "test",
                    "state": {"units": "metric"},
                },
                "conversation": [
                    {
                        "user_content": {"parts": [{"text": "Will it rain?"}]},
                        "final_response": {"parts": [{"text": "Where are you?"}]},
                        "intermediate_data": {
                            "tool_uses": [{"name": "find_location", "args": {}}],
                        },
                    },
                    {
                        "user_content": {"parts": [{"text": "In Lyon."}]},
                        "final_response": {
                            "parts": [
                                {"text": "Internal deduction", "thought": True},
                                {"text": "Rain is likely."},
                                {"text": "Bring a jacket."},
                            ],
                        },
                        "intermediate_data": {
                            "invocation_events": [
                                {
                                    "author": "weather",
                                    "content": {
                                        "parts": [
                                            {
                                                "function_call": {
                                                    "name": "get_forecast",
                                                    "args": {"city": "Lyon"},
                                                }
                                            }
                                        ]
                                    },
                                }
                            ]
                        },
                    },
                ],
            }
        ],
    }


def test_round_trip(eval_set: dict[str, Any]) -> None:
    grader = {"id": "answer", "type": "exact_match", "params": {}}
    suite = json.loads(json.dumps(to_openeval(eval_set, grader=grader)))
    assert validate_suite(suite).valid
    assert suite["id"] == "weather"
    assert suite["name"] == "Weather assistant"
    assert suite["graders"] == [grader]
    case = suite["test_cases"][0]
    assert case["input"] == ["Will it rain?", "In Lyon."]
    assert case["expected_output"] == "Rain is likely.\nBring a jacket."
    assert case["expected_tools"] == ["find_location", "get_forecast"]
    assert case["graders"] == ["answer"]
    assert from_openeval(suite) == eval_set


def test_legacy_agentevals_example_shape() -> None:
    source = {
        "eval_set_id": "dice",
        "eval_cases": [
            {
                "case_id": "greeting",
                "conversation": [
                    {
                        "user_content": {"parts": [{"text": "Hello"}]},
                        "agent_content": {"parts": [{"text": "I can roll dice."}]},
                    }
                ],
            }
        ],
    }
    suite = to_openeval(source)
    assert validate_suite(suite).valid
    assert suite["graders"][0]["type"] == "human"
    assert suite["test_cases"][0]["id"] == "greeting"
    assert suite["test_cases"][0]["input"] == "Hello"
    assert suite["test_cases"][0]["expected_output"] == "I can roll dice."
    assert from_openeval(suite) == source


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        ([], "at least one eval case"),
        ([{"eval_id": "sim", "conversation_scenario": {}}], "static conversation"),
        (
            [{"eval_id": "blank", "conversation": [{"user_content": {"parts": []}}]}],
            "without usable text",
        ),
    ],
)
def test_rejects_unsupported_inputs(cases: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        to_openeval({"eval_set_id": "unsupported", "eval_cases": cases})


def test_reverse_requires_matching_source_metadata(eval_set: dict[str, Any]) -> None:
    suite = to_openeval(eval_set)
    del suite["test_cases"][0]["metadata"]
    with pytest.raises(ValueError, match="missing matching Google ADK source metadata"):
        from_openeval(suite)


def _adk_installed() -> bool:
    return find_spec("google") is not None and find_spec("google.adk") is not None


@pytest.mark.skipif(not _adk_installed(), reason="google-adk is not installed")
def test_typed_google_adk_evalset(eval_set: dict[str, Any]) -> None:
    from google.adk.evaluation.eval_case import get_all_tool_calls
    from google.adk.evaluation.eval_set import EvalSet

    model = EvalSet.model_validate(eval_set)
    suite = to_openeval(model)
    assert validate_suite(suite).valid
    conversation = model.eval_cases[0].conversation
    assert conversation is not None
    expected_tools = [
        call.name
        for turn in conversation
        for call in get_all_tool_calls(turn.intermediate_data)
    ]
    assert suite["test_cases"][0]["expected_tools"] == expected_tools
    assert EvalSet.model_validate(from_openeval(suite)) == model
