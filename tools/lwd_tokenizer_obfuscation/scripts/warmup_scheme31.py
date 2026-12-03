"""Warm one scheme 3.1 service instance before admitting application traffic.

Run after HTTP startup and wait for success before opening the traffic gate.
vLLM creates its structured-output backend lazily: a successful health request
does not initialize its compiler or TokenizerInfo. This constrained completion
does. Failure must leave the instance unready; this command never retries or
silently falls back to unconstrained generation.

For a persistent trusted service, call ``warmup(existing_client)`` to reuse its
already bound frontend. Default mode performs semantic rewriting only; trusted
A/B diagnostics are explicitly optional. Run per process/profile after restart;
one request through a load balancer does not warm every replica. This operation
does not precompile future schemas or guarantee a latency SLA by itself.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import TrustedOutputDecoder, serialize_envelope
from mixed_tokenizer.transport import carrier_to_bytes

WARMUP_REGEX = "0"


def warmup(
    client: TrustedInferenceClient,
    *,
    served_model_name: str = "mixed-tiny",
    timeout: float = 120.0,
) -> dict:
    """Perform and verify a real constrained request using an existing client.

    ``0`` is fixed by every supported restricted profile and is a complete
    one-token literal in the demo vocabulary. It follows the selected trusted
    rewrite/debug mode and normal cloud-side native compilation.
    A different/custom vocabulary without that token fails explicitly instead
    of being marked ready from an empty/truncated response.
    """
    if client.constraint_registrar is None:
        raise ValueError("warmup requires an online constraint registrar")
    if not isinstance(served_model_name, str) or not served_model_name:
        raise ValueError("warmup requires a served model name")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("warmup timeout must be a finite positive number")
    started = time.perf_counter()
    admitted = client.constraint_registrar.register("regex", WARMUP_REGEX)
    body = {
        "model": served_model_name,
        "prompt": serialize_envelope(client.frontend.prepare_text(WARMUP_REGEX)),
        "structured_outputs": admitted.mixed_request,
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
        "skip_special_tokens": False,
    }
    request = urllib.request.Request(
        client.base_url + "/v1/completions",
        data=canonical_json(body),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError("warmup completion did not return HTTP 200")
        document = json.load(response)
    if not isinstance(document, dict) or "error" in document:
        raise ValueError("warmup completion returned invalid response data")
    choices = document.get("choices")
    usage = document.get("usage")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") not in {"length", "stop"}
        or not isinstance(usage, dict)
        or type(usage.get("completion_tokens")) is not int
        or usage["completion_tokens"] != 1
    ):
        raise ValueError("warmup requires one completed one-token response")
    restored = TrustedOutputDecoder(client.mapping).feed_bytes(
        carrier_to_bytes(choices[0].get("text")), final=True
    )
    if restored != WARMUP_REGEX:
        raise ValueError("warmup output did not match its exact constraint")
    return {
        "status": "READY",
        "profile_id": client.constraint_registrar.runtime.profile_id,
        "request_elapsed_ms": (time.perf_counter() - started) * 1000,
        "warmup_regex": WARMUP_REGEX,
        "max_tokens": 1,
        "scope": "one_inference_instance_and_profile",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--trusted-map", required=True, type=Path)
    parser.add_argument("--scheme31-config", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8127")
    parser.add_argument("--served-model-name", default="mixed-tiny")
    parser.add_argument("--timeout", default=120.0, type=float)
    parser.add_argument("--debug-ab-validation", action="store_true")
    args = parser.parse_args(argv)

    # Initialization belongs to service readiness, not per-request execution.
    # The same constructors are used by the normal trusted inference client.
    from mixed_tokenizer.build import load_trusted_mapping
    from mixed_tokenizer.runtime import MixedTokenizer
    from mixed_tokenizer.scheme31_rewriter import load_constraint_handler

    runtime = MixedTokenizer.from_file(args.artifact)
    mapping = load_trusted_mapping(
        args.trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    registrar = load_constraint_handler(
        runtime,
        mapping,
        args.scheme31_config,
        source_dir=args.source_dir,
        debug_ab_validation=args.debug_ab_validation,
    )
    client = TrustedInferenceClient(
        args.source_dir,
        args.artifact,
        args.trusted_map,
        args.base_url,
        constraint_registrar=registrar,
    )
    result = warmup(
        client, served_model_name=args.served_model_name, timeout=args.timeout
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
