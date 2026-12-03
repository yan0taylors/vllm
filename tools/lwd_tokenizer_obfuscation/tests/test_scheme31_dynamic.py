"""Online admission lifecycle tests using actual native compiled products.

The small full-byte vocabulary isolates publication, key and concurrency errors
from model execution. Actual service/full-vocabulary coverage is kept in E2E.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import test_scheme31_registration as fixtures
import xgrammar as xgr

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.scheme31_certificate import CertificateError
from mixed_tokenizer.scheme31_config import compiler_options
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_runtime import Scheme31Registry, Scheme31Runtime


class DynamicAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.RegistrationTests.setUpClass()
        cls.fixture = fixtures.RegistrationTests

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = self.directory / "dynamic.json"
        self.database = self.directory / "admissions.sqlite"

    def registrar(self, **kwargs):
        return ConstraintRegistrar(
            self.fixture.runtime,
            self.fixture.mapping,
            self.fixture.info,
            policy="jf_cjk",
            **kwargs,
        )

    def deploy(self, *, store_capacity=8, validation_capacity=8):
        registrar = self.registrar(validation_cache_capacity=validation_capacity)
        registrar.write_dynamic_config(
            self.config, self.database, max_entries=store_capacity
        )
        registry = Scheme31Registry.from_file(self.config)
        runtime = Scheme31Runtime(
            self.fixture.runtime,
            self.fixture.runtime.model_vocab_size,
            disable_any_whitespace=False,
            num_speculative_tokens=0,
            registry=registry,
        )
        return registrar, registry, runtime

    def test_empty_startup_accepts_new_schema_without_reloading_registry(self):
        registrar, registry, runtime = self.deploy()
        self.assertEqual(registry.store.cache_info()["size"], 0)
        self.assertEqual(registrar.cache_info()["certifications"], 0)
        admitted = registrar.register("regex", "[gh]*j[gh]*")
        registry.validate_http_request({"structured_outputs": admitted.mixed_request})
        spec = admitted.mixed_request["regex"]
        compiled = runtime.create_compiler().compile_regex(spec)
        runtime.admit_compiled("regex", spec, compiled, {256})
        with self.assertRaises(ValueError):
            registry.validate_http_request(
                {"structured_outputs": admitted.original_request}
            )

    def test_same_schema_reuses_certificate_and_runtime_rejects_foreign_compiler(self):
        registrar, _, runtime = self.deploy()
        first = registrar.register("regex", "[gh]*j[gh]*")
        second = registrar.register("regex", "[gh]*j[gh]*")
        self.assertEqual(registrar.cache_info()["certifications"], 1)
        self.assertEqual(registrar.cache_info()["hits"], 1)
        self.assertEqual(first.registry_entry, second.registry_entry)
        compiler = xgr.GrammarCompiler(
            runtime.tokenizer_info, **runtime.compiler_options
        )
        with self.assertRaises(ValueError):
            runtime.admit_compiled(
                "regex",
                second.mixed_request["regex"],
                compiler.compile_regex("z*"),
                {256},
            )

    def test_failed_certificate_never_publishes_or_enters_validation_cache(self):
        registrar, registry, _ = self.deploy()
        for _ in range(2):
            with self.assertRaises(CertificateError):
                registrar.register("regex", "[gh]+")
        self.assertEqual(registrar.cache_info()["size"], 0)
        self.assertEqual(registrar.cache_info()["certifications"], 0)
        self.assertEqual(registry.store.cache_info()["size"], 0)

    def test_validation_lru_and_published_eviction_recover_on_readmission(self):
        registrar, registry, _ = self.deploy(store_capacity=1, validation_capacity=2)
        first = registrar.register("regex", "[gh]*")
        registrar.register("regex", "[gj]*")
        with self.assertRaises(ValueError):
            registry.validate_http_request({"structured_outputs": first.mixed_request})
        registrar.register("regex", "[gh]*")
        registry.validate_http_request({"structured_outputs": first.mixed_request})
        self.assertEqual(registrar.cache_info()["certifications"], 2)
        registrar.register("regex", "[gk]*")
        registrar.register("regex", "[gj]*")
        self.assertEqual(registrar.cache_info()["certifications"], 4)
        self.assertEqual(registrar.cache_info()["evictions"], 2)
        self.assertEqual(registry.store.cache_info()["size"], 1)

    def test_clear_validation_native_and_published_caches_requires_new_certificate(
        self,
    ):
        registrar, registry, _ = self.deploy()
        admitted = registrar.register("regex", "[gh]*")
        registrar.clear_cache(clear_native=True, clear_published=True)
        self.assertEqual(registrar.cache_info()["size"], 0)
        with self.assertRaises(ValueError):
            registry.validate_http_request(
                {"structured_outputs": admitted.mixed_request}
            )
        registrar.register("regex", "[gh]*")
        self.assertEqual(registrar.cache_info()["certifications"], 2)

    def test_concurrent_duplicate_requests_single_flight_and_cache_clear_generation(
        self,
    ):
        registrar, registry, _ = self.deploy()
        started, release = threading.Event(), threading.Event()
        original = registrar._compile_pair

        def delayed(*args):
            started.set()
            if not release.wait(10):
                raise AssertionError("single-flight test timed out")
            return original(*args)

        with (
            patch.object(registrar, "_compile_pair", delayed),
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            jobs = [pool.submit(registrar.register, "regex", "[gh]*") for _ in range(4)]
            self.assertTrue(started.wait(10))
            deadline = time.monotonic() + 10
            while registrar.cache_info()["waits"] < 3 and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertEqual(registrar.cache_info()["waits"], 3)
            with self.assertRaises(ValueError):
                registrar.clear_cache(clear_native=True)
            registrar.clear_cache()
            release.set()
            results = [job.result(timeout=10) for job in jobs]
        self.assertEqual(registrar.cache_info()["certifications"], 1)
        self.assertEqual(registrar.cache_info()["size"], 0)
        for result in results:
            registry.validate_http_request({"structured_outputs": result.mixed_request})

    def test_concurrent_distinct_requests_publish_independent_validated_entries(self):
        registrar, registry, _ = self.deploy()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(
                pool.map(
                    lambda pattern: registrar.register("regex", pattern),
                    ["[gh]*", "[gj]*", "[gk]*", "[gm]*"],
                )
            )
        self.assertEqual(registrar.cache_info()["certifications"], 4)
        for result in results:
            registry.validate_http_request({"structured_outputs": result.mixed_request})

    def test_returned_dicts_and_native_wrapper_cannot_poison_cached_admission(self):
        registrar, registry, runtime = self.deploy()
        result = registrar.register("regex", "[gh]*")
        expected = copy.deepcopy(result.registry_entry)
        expected_compiled = result.mixed_compiled.serialize_json()
        result.registry_entry["certificate"]["mixed_compiled_sha256"] = "0" * 64
        result.mixed_request["regex"] = "evil"
        wrong = registrar.mixed_compiler.compile_regex("z*")
        with self.assertRaises(AttributeError):
            result.mixed_compiled._handle = wrong._handle
        result.mixed_compiled._init_handle(wrong._handle)
        again = registrar.register("regex", "[gh]*")
        self.assertEqual(again.registry_entry, expected)
        self.assertEqual(again.mixed_compiled.serialize_json(), expected_compiled)
        compiled = runtime.create_compiler().compile_regex(again.mixed_request["regex"])
        runtime.admit_compiled("regex", again.mixed_request["regex"], compiled, {256})
        entry = registry.entry("regex", again.mixed_request["regex"], {256})
        entry["certificate"].clear()
        registry.validate_http_request({"structured_outputs": again.mixed_request})

    def test_stop_context_is_part_of_admission_identity(self):
        registrar, registry, runtime = self.deploy()
        admitted = registrar.register("regex", "[gh]*", stop_token_ids=[103])
        with self.assertRaises(ValueError):
            registry.validate_http_request(
                {"structured_outputs": admitted.mixed_request}
            )
        registry.validate_http_request(
            {"structured_outputs": admitted.mixed_request, "stop_token_ids": [103]}
        )
        runtime.admit_compiled(
            "regex",
            admitted.mixed_request["regex"],
            runtime.create_compiler().compile_regex(admitted.mixed_request["regex"]),
            {103, 256},
        )
        registrar.register("regex", "[gh]*")
        self.assertEqual(registrar.cache_info()["certifications"], 2)

    def test_eviction_after_http_check_still_rejects_before_matcher_creation(self):
        registrar, registry, runtime = self.deploy(store_capacity=1)
        first = registrar.register("regex", "[gh]*")
        registry.validate_http_request({"structured_outputs": first.mixed_request})
        registrar.register("regex", "[gj]*")
        with self.assertRaises(ValueError):
            runtime.admit_compiled(
                "regex", first.mixed_request["regex"], first.mixed_compiled, {256}
            )

    def test_failed_single_flight_notifies_all_waiters_and_allows_later_request(self):
        registrar, registry, _ = self.deploy()
        started, release = threading.Event(), threading.Event()
        original = registrar._compile_pair

        def delayed(*args):
            started.set()
            if not release.wait(10):
                raise AssertionError("single-flight failure test timed out")
            return original(*args)

        with (
            self.assertLogs(
                "mixed_tokenizer.scheme31_registration", level="ERROR"
            ) as alarms,
            patch.object(registrar, "_compile_pair", delayed),
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            jobs = [pool.submit(registrar.register, "regex", "[gh]+") for _ in range(3)]
            self.assertTrue(started.wait(10))
            deadline = time.monotonic() + 10
            while registrar.cache_info()["waits"] < 2 and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertEqual(registrar.cache_info()["waits"], 2)
            release.set()
            for job in jobs:
                with self.assertRaises(CertificateError):
                    job.result(timeout=10)
        self.assertEqual(registrar.cache_info()["inflight"], 0)
        self.assertEqual(registrar.cache_info()["size"], 0)
        self.assertEqual(registry.store.cache_info()["size"], 0)
        self.assertEqual(registrar.cache_info()["certification_rejections"], 1)
        self.assertEqual(len(alarms.records), 1)
        self.assertIn("SCHEME31_AB_VALIDATION_REJECTED", alarms.output[0])
        admitted = registrar.register("regex", "[gh]*")
        registry.validate_http_request({"structured_outputs": admitted.mixed_request})

    def test_profile_version_options_and_full_ti_bind_store_and_reconnection(self):
        _registrar, registry, _ = self.deploy()
        reconnected = ConstraintRegistrar.from_dynamic_config(
            self.fixture.runtime, self.fixture.mapping, self.fixture.info, self.config
        )
        admitted = reconnected.register("regex", "[gh]*")
        registry.validate_http_request({"structured_outputs": admitted.mixed_request})
        original = json.loads(self.config.read_text())
        for field, replacement in (
            ("profile_id", "22222222-2222-4222-8222-222222222222"),
            ("xgrammar_version", "0.2.9"),
            ("compiler_options", compiler_options() | {"max_threads": 1}),
            ("tokenizer_info_digest", "b" * 64),
            ("reference_tokenizer_info_digest", "b" * 64),
        ):
            with self.subTest(field=field):
                self.config.write_bytes(canonical_json(original | {field: replacement}))
                with self.assertRaises(ValueError):
                    Scheme31Registry.from_file(self.config)
        self.config.write_bytes(canonical_json(original))
        with self.assertRaises(ValueError):
            self.registrar(
                compiler_options=compiler_options() | {"max_threads": 1}
            ).bind_dynamic_config(self.config)
        with self.assertRaises(ValueError):
            registry.store.publish(admitted.registry_entry)

    def test_already_running_other_process_observes_publication(self):
        registrar, _, _ = self.deploy()
        code = (
            "import json,sys\n"
            "from pathlib import Path\n"
            "from mixed_tokenizer.scheme31_runtime import Scheme31Registry\n"
            "registry=Scheme31Registry.from_file(Path(sys.argv[1]))\n"
            "print('READY',flush=True)\n"
            "registry.validate_http_request(json.loads(input()))\n"
            "print('ADMITTED',flush=True)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-B", "-c", code, str(self.config)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertEqual(process.stdout.readline().strip(), "READY")
            admitted = registrar.register("regex", "[gh]*")
            output, error = process.communicate(
                json.dumps({"structured_outputs": admitted.mixed_request}) + "\n",
                timeout=20,
            )
            self.assertEqual(process.returncode, 0, error)
            self.assertEqual(output.strip(), "ADMITTED")
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_compiler_configuration_accepts_native_modes_and_rejects_bad_types(self):
        for threads, enabled in ((1, False), (8, False), (1, True), (8, True)):
            options = {
                "max_threads": threads,
                "cache_enabled": enabled,
                "cache_limit_bytes": 1024 * 1024 if enabled else 0,
            }
            admitted = self.registrar(compiler_options=options).register(
                "regex", "[gh]*"
            )
            self.assertEqual(
                admitted.registry_entry["certificate"]["status"], "CERTIFIED"
            )
        for field, value in (
            ("max_threads", True),
            ("max_threads", 0),
            ("cache_enabled", 1),
            ("cache_limit_bytes", -1),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.registrar(compiler_options=compiler_options() | {field: value})


if __name__ == "__main__":
    unittest.main()
