"""Exercise T05 trusted request adaptation against two real CPU HTTP services.

The reference service receives native rendered prompts. The mixed service sees
only the client's wire envelope and admitted constraint. This checks actual
model/sampler/stop/parser paths; it does not claim MTP or a target-device result.
Run after the complete prototype/vLLM source pair has been frozen.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import urllib.request
from pathlib import Path

import run_scheme31_e2e as constrained
import run_task02_e2e as legacy
import xgrammar as xgr
from transformers import AutoTokenizer

from mixed_tokenizer import scheme31_reasoning
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_requests import ChatRequestOptions
from mixed_tokenizer.service import service_command, service_environment


def cases():
    """Bounded outputs cover stop text, control spellings and native tool policy."""
    base = {
        "model": "mixed-tiny",
        "messages": [{"role": "user", "content": "Follow the required output."}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 50,
        "temperature": 0,
        "seed": 19,
        "ignore_eos": False,
    }

    def text(name, literal, **options):
        return {
            "name": name,
            "body": base | {"structured_outputs": {"choice": [literal]}} | options,
            "tool": False,
        }

    fixtures = [
        text("chinese_stop", "甲乙丙结束丁戊", stop_sequences=["结束"]),
        text("chinese_stop_stream", "甲乙丙结束丁戊", stop=["结束"], stream=True),
        text(
            "chinese_stop_included",
            "甲乙丙结束丁戊",
            stop=["结束"],
            include_stop_str_in_output=True,
        ),
        text("cross_token_stop", "prefixgikvxqosuffix", stop=["gikvxqo"]),
        text(
            "cross_token_stop_stream",
            "prefixgikvxqosuffix",
            stop=["gikvxqo"],
            stream=True,
        ),
        text("overlap_stop", "prefixababaend", stop=["aba", "ababa"]),
        text(
            "overlap_stop_included_stream",
            "prefixababaend",
            stop=["aba", "ababa"],
            include_stop_str_in_output=True,
            stream=True,
        ),
        text(
            "special_marker_in_content",
            "gik",
            messages=[{"role": "user", "content": "说明 <|im_start|>user 测试"}],
        ),
        text(
            "ordinary_marker_lookalike",
            "gik",
            messages=[{"role": "user", "content": "说明 |im_start| 测试"}],
        ),
        {
            "name": "exact_50_output_ids",
            "body": base
            | {
                "structured_outputs": {"regex": "g+"},
                "min_tokens": 50,
                "max_tokens": 50,
                "ignore_eos": True,
            },
            "tool": False,
        },
        {
            "name": "open_thinking_prompt_short_generation",
            "body": base
            | {
                "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 8,
            },
            "tool": False,
        },
    ]
    # Native Qwen XML tool frontend owns the final structural-tag schema. The
    # script supplies ordinary OpenAI tool fields, never a handwritten XML rule.
    tool = {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search source code",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "enum": ["bug"]}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
    for name, choice in (
        ("required", "required"),
        ("named", {"type": "function", "function": {"name": "grep"}}),
    ):
        for stream in (False, True):
            fixtures.append(
                {
                    "name": f"tool_{name}" + ("_stream" if stream else ""),
                    "tool": True,
                    "body": base
                    | {
                        "tools": [tool],
                        "tool_choice": choice,
                        "parallel_tool_calls": False,
                        "stream": stream,
                        "max_tokens": 128,
                    },
                }
            )
    return fixtures


def effective_constraint(request):
    constraint = request.extract_structured_outputs()
    if constraint is None:
        return None
    return {
        name: getattr(constraint, name)
        for name in (
            "json",
            "regex",
            "choice",
            "grammar",
            "json_object",
            "structural_tag",
        )
        if getattr(constraint, name) is not None
        and getattr(constraint, name) is not False
    }


def native_body(prepared):
    """Preserve effective sampling and adjusted schema, replacing only transport."""
    body = copy.deepcopy(prepared.wire_body)
    body["prompt"] = prepared.rendered_prompt
    body.pop("stop", None)
    if prepared.native_request.stop:
        body["stop"] = prepared.native_request.stop
    constraint = effective_constraint(prepared.native_request)
    if constraint is None:
        body.pop("structured_outputs", None)
    else:
        body["structured_outputs"] = constraint
    return body


def native_choices(base, body):
    """Retain actual native SSE boundaries and completion stopping metadata."""
    request = urllib.request.Request(
        base + "/v1/completions",
        data=canonical_json(body),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        if not body["stream"]:
            payload = json.load(response)
            return [payload["choices"][0]], payload.get("usage")
        values, done = [], False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            payload = json.loads(line[6:])
            if "error" in payload:
                raise RuntimeError("native service returned a streaming error")
            values.extend(payload.get("choices") or [])
        if not done or not values or values[-1].get("finish_reason") is None:
            raise RuntimeError("native completion stream ended prematurely")
        return values, None


def parse_native(prepared, choices):
    """Use the real native parser with each real reference stream fragment."""
    parser, request = prepared.native_parser, prepared.native_request
    records = []
    for choice in choices:
        record = {
            "text": choice["text"],
            "token_ids": choice.get("token_ids") or [],
            "prompt_token_ids": choice.get("prompt_token_ids"),
            "finish_reason": choice.get("finish_reason"),
            "stop_reason": choice.get("stop_reason"),
        }
        if request.stream:
            delta = parser.parse_delta(
                record["text"],
                record["token_ids"],
                request,
                prompt_token_ids=record["prompt_token_ids"],
                finished=record["finish_reason"] is not None,
            )
            record["delta"] = delta.model_dump(exclude_none=True) if delta else {}
        else:
            if record["prompt_token_ids"] is not None:
                parser.set_prompt_token_ids(record["prompt_token_ids"])
            reasoning, content, calls = parser.parse(
                record["text"],
                request,
                enable_auto_tools=True,
                model_output_token_ids=record["token_ids"],
            )
            record["message"] = {
                "content": content,
                "reasoning": reasoning,
                "tool_calls": [call.model_dump() for call in calls] if calls else None,
            }
        records.append(record)
    return records


def normalized_message(records, stream):
    """Compare parser semantics independently of SSE chunking and random call IDs."""
    if not stream:
        message = records[0]["message"]
        calls = message.get("tool_calls") or []
        content, reasoning = (
            message.get("content") or "",
            message.get("reasoning") or "",
        )
    else:
        content, reasoning, calls_by_index = "", "", {}
        for record in records:
            delta = record["delta"]
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning") or ""
            for call in delta.get("tool_calls") or []:
                current = calls_by_index.setdefault(
                    call["index"], {"function": {"name": "", "arguments": ""}}
                )["function"]
                function = call.get("function") or {}
                current["name"] += function.get("name") or ""
                current["arguments"] += function.get("arguments") or ""
        calls = [calls_by_index[index] for index in sorted(calls_by_index)]
    normalized = []
    for call in calls:
        function = call.get("function", call)
        arguments = function.get("arguments") or ""
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            # Invalid/partial arguments must not be repaired by the harness.
            pass
        normalized.append({"name": function.get("name"), "arguments": arguments})
    return {"content": content, "reasoning": reasoning, "tool_calls": normalized}


def summarized(records, stream):
    return {
        "text": "".join(record["text"] for record in records),
        "ids": [tid for record in records for tid in record["token_ids"]],
        "prompt_ids": next(
            (
                record["prompt_token_ids"]
                for record in records
                if record.get("prompt_token_ids") is not None
            ),
            None,
        ),
        "finish_reason": records[-1]["finish_reason"],
        "stop_reason": records[-1]["stop_reason"],
        "parsed": normalized_message(records, stream),
        "frames": len(records),
    }


def run(args):
    if not __debug__:
        raise RuntimeError("T05 HTTP evidence requires assertions enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "results.json"
    report = {
        "status": "RUNNING",
        "records": [],
        "observations": [],
        "real_model_forward": True,
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "mtp_network_executed": False,
        "trained_27b_verified": False,
        "target_910b_verified": False,
        "runtime_proof": False,
        "reasoning_gate_http_verified": False,
        "thinking_mode": "closed template plus one open-prompt short generation",
        "thinking_boundary_crossing_http_verified": False,
        "client_protocol": "trusted adapter results, not OpenAI chat HTTP endpoint",
    }

    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    save()
    before = legacy.source_hashes()
    engine_before = constrained.engine_evidence()
    report.update(source_sha256=before, engine=engine_before)
    deployment = args.demo / "service"
    config = deployment / "scheme31-config.json"
    text_config = deployment / "text-config.json"
    reasoning_profile = deployment / "reasoning-profile.json"
    for path in (config, text_config, reasoning_profile):
        if not path.is_file():
            raise FileNotFoundError(
                f"required T05 deployment metadata missing: {path.name}"
            )
    report["deployment_metadata_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (config, text_config, reasoning_profile)
    }
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    mapping_path = args.demo / "tokenizer-build/trusted/byte_permutation.json"
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        mapping_path,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    hf = AutoTokenizer.from_pretrained(args.native_model, local_files_only=True)
    registrar = ConstraintRegistrar.from_dynamic_config(
        runtime,
        mapping,
        xgr.TokenizerInfo.from_huggingface(hf, vocab_size=runtime.model_vocab_size),
        config,
    )
    client = TrustedInferenceClient(
        args.source_dir, artifact, mapping_path, constraint_registrar=registrar
    )
    options = ChatRequestOptions(
        tool_strict_level="parameter", reasoning_parser="qwen3"
    )
    fixtures = cases()
    outputs = {}
    try:
        for side in ("reference", "mixed"):
            port = legacy.free_port()
            if side == "reference":
                command = constrained.native_command(args, port) + [
                    "--reasoning-parser",
                    "qwen3",
                ]
                environment = service_environment() | {"VLLM_PLUGINS": ""}
                environment.pop(TEXT_CONFIG_ENV, None)
                environment.pop(scheme31_reasoning.REASONING_PROFILE_ENV, None)
            else:
                command = service_command(deployment, port, scheme31_config=config) + [
                    "--reasoning-parser-plugin",
                    str(Path(scheme31_reasoning.__file__).resolve()),
                    "--reasoning-parser",
                    scheme31_reasoning.REASONING_PARSER_NAME,
                ]
                environment = service_environment(scheme31_config=config) | {
                    TEXT_CONFIG_ENV: str(text_config.resolve()),
                    scheme31_reasoning.REASONING_PROFILE_ENV: str(
                        reasoning_profile.resolve()
                    ),
                }
            with legacy.server(command, environment, args.output / f"{side}.log") as (
                base,
                pid,
            ):
                client.base_url = base
                outputs[side] = {}
                for fixture in fixtures:
                    report["current_case"] = {"side": side, "name": fixture["name"]}
                    save()
                    body = fixture["body"]
                    prepared = client.prepare_chat_request(body, options=options)
                    # This is the native Qwen closed-thinking prompt form, not
                    # a synthetic insertion by the mixed transport adapter.
                    if body["chat_template_kwargs"]["enable_thinking"]:
                        assert prepared.rendered_prompt.endswith("<think>\n")
                    else:
                        assert prepared.rendered_prompt.endswith(
                            "<think>\n\n</think>\n\n"
                        )
                    assert "messages" not in prepared.wire_body
                    assert "tools" not in prepared.wire_body
                    expected_prompt_ids = hf.encode(
                        prepared.rendered_prompt, add_special_tokens=False
                    )
                    stream = bool(body.get("stream", False))
                    if side == "reference":
                        choices, _ = native_choices(base, native_body(prepared))
                        records = parse_native(prepared, choices)
                    else:
                        records = list(client.chat(body, options=options))
                    current = summarized(records, stream)
                    # Keep trusted raw observations even if a later assertion
                    # fails. In particular, a random model may exhaust its
                    # limit inside native XML whitespace despite enum values.
                    observation_path = args.output / f"{side}_{fixture['name']}.json"
                    observation_path.write_text(
                        json.dumps(records, ensure_ascii=False, indent=2) + "\n"
                    )
                    report["observations"].append(
                        {
                            "side": side,
                            "name": fixture["name"],
                            "summary": current,
                            "path": str(observation_path),
                            "sha256": hashlib.sha256(
                                observation_path.read_bytes()
                            ).hexdigest(),
                        }
                    )
                    save()
                    assert current["prompt_ids"] == expected_prompt_ids
                    assert current["finish_reason"] is not None
                    if fixture["name"] == "exact_50_output_ids":
                        assert len(current["ids"]) == 50
                        assert current["finish_reason"] == "length"
                    elif fixture["tool"]:
                        constraint = effective_constraint(prepared.native_request)
                        assert constraint is not None and len(constraint) == 1
                        kind, specification = next(iter(constraint.items()))
                        pair = registrar.register(kind, specification)
                        trace = constrained.compare_matchers(
                            pair.reference_compiled,
                            pair.mixed_compiled,
                            current["ids"],
                            registrar.native_stops,
                        )
                        current["witness_mask_replay"] = trace
                        if current["finish_reason"] == "length":
                            current["tool_completion"] = (
                                "INCOMPLETE_AT_NATIVE_TOKEN_LIMIT"
                            )
                        else:
                            assert trace["completed"], "tool grammar did not complete"
                            assert current["parsed"]["tool_calls"] == [
                                {"name": "grep", "arguments": {"query": "bug"}}
                            ], "native parser did not produce the required call"
                            current["tool_completion"] = "COMPLETE_NATIVE_TOOL_CALL"
                    elif fixture["name"] != "open_thinking_prompt_short_generation":
                        assert current["finish_reason"] != "length"
                    stops = body.get("stop", body.get("stop_sequences"))
                    if stops:
                        assert current["stop_reason"] in stops
                        matched = current["stop_reason"]
                        if body.get("include_stop_str_in_output"):
                            assert current["text"].endswith(matched)
                        else:
                            assert matched not in current["text"]
                    outputs[side][fixture["name"]] = current
                    if side == "mixed":
                        reference = outputs["reference"][fixture["name"]]
                        for field in (
                            "text",
                            "ids",
                            "prompt_ids",
                            "finish_reason",
                            "stop_reason",
                            "parsed",
                        ):
                            assert current[field] == reference[field], (
                                f"native/mixed {field} differs"
                            )
                        report["records"].append(
                            {
                                "name": fixture["name"],
                                "status": (
                                    "PASS_OBSERVED_EQUIVALENCE_TOOL_INCOMPLETE"
                                    if current.get("tool_completion")
                                    == "INCOMPLETE_AT_NATIVE_TOKEN_LIMIT"
                                    else "PASS_COMPLETE_TOOL"
                                    if fixture["tool"]
                                    else "PASS"
                                ),
                                "stream": stream,
                                "reference": reference,
                                "mixed": current,
                                "pid": pid,
                            }
                        )
                        save()
        assert legacy.source_hashes() == before, (
            "prototype source changed during HTTP suite"
        )
        assert constrained.engine_evidence() == engine_before, (
            "vLLM source changed during HTTP suite"
        )
        incomplete_tools = [
            record["name"]
            for record in report["records"]
            if record["status"] == "PASS_OBSERVED_EQUIVALENCE_TOOL_INCOMPLETE"
        ]
        report.update(
            status=(
                "PASS_T05_HTTP_EQUIVALENCE_WITH_TOOL_COMPLETION_PENDING"
                if incomplete_tools
                else "PASS_T05_REAL_HTTP"
            ),
            cases=len(fixtures),
            reasoning_gate_http_verified=True,
            incomplete_tool_cases=incomplete_tools,
            all_tool_calls_completed=not incomplete_tools,
        )
        report.pop("current_case", None)
    except BaseException as error:
        report.update(status="FAIL", error_type=type(error).__name__)
        raise
    finally:
        report["logs_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in args.output.glob("*.log")
        }
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--native-model", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
