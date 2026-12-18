import json
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
from unittest.mock import MagicMock, Mock, patch

from .backends.http_server import measure_request, run_server
from .backends.llama_cpp import runtime_flags
from .runner import main, parse_args, request_comparisons
from .types import RequestResult
from .utils import get_iteration_prompt, summarize_runs


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.config = parse_args(["-b", "opengp,llama_cpp", "-n", "2", "-t", "10"])
        self.rows = [
            RequestResult(1, 20, 10, 100, "length", "first"),
            RequestResult(2, 30, 10, 900, "length", "second"),
        ]

    def compare(self, rows):
        left = summarize_runs("opengp", self.rows)
        right = summarize_runs("llama_cpp", rows)
        return request_comparisons([left, right], self.config)[0]

    def test_uses_total_time_for_both_throughput_and_speedup(self):
        self.assertEqual(summarize_runs("opengp", self.rows).output_tps, 20)
        pair = self.compare([replace(self.rows[1], wall_ms=300), replace(self.rows[0], wall_ms=200)])
        self.assertEqual(pair["request_speedup"], 2)
        self.assertEqual(pair["matched"], 2)

    def test_missing_prompt_mismatch_and_early_stop_suppress_ratio(self):
        a, b = self.rows
        for rows in ([a], [a, replace(b, request_sha256="different")],
                     [a, replace(b, prompt_tokens=29)], [a, replace(b, generated_tokens=9)],
                     [a, replace(b, finish_reason="stop")]):
            with self.subTest(rows=rows):
                pair = self.compare(rows)
                self.assertIsNone(pair["request_speedup"])
                self.assertEqual(list(pair["excluded"]), [2])

    def test_automatic_fit_leaves_layer_count_unset(self):
        config = replace(self.config, device="gpu")
        with patch("bench.backends.llama_cpp.fit_margin_mb", return_value=768):
            flags, _, _ = runtime_flags(config)
        self.assertNotIn("-ngl", flags)
        self.assertEqual(flags[flags.index("--fit-target") + 1], "768")
        flags, _, _ = runtime_flags(replace(config, gpu_layers=8))
        self.assertEqual(flags[flags.index("-ngl") + 1], "8")
        self.assertEqual(flags[flags.index("--fit") + 1], "off")

    def test_native_diagnostics_never_rank_and_http_preserves_prompt(self):
        self.assertEqual(get_iteration_prompt(self.config, 2), self.config.prompt)
        self.assertEqual(request_comparisons([], replace(self.config, measurement="native")), [])

    def test_transport_rejects_missing_usage_and_records_full_reply_time(self):
        with patch("bench.backends.http_server.http.client.HTTPConnection") as http, \
             patch("bench.backends.http_server.time.perf_counter", side_effect=[1, 1.5, 2, 2.25]):
            conn = http.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.side_effect = [
                b'{"choices":[{"finish_reason":"length","message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":20,"completion_tokens":10}}',
                b'{"choices":[{"finish_reason":"length","message":{"role":"assistant","content":"ok"}}]}',
            ]
            row = measure_request("localhost", 123, "model", "hello", 10, 5, system_prompt="system")
            self.assertEqual(row.wall_ms, 500)
            self.assertEqual(row.generated_tokens, 10)
            payload = json.loads(conn.request.call_args.args[2])
            self.assertEqual(payload["messages"], [
                {"role": "system", "content": "system"}, {"role": "user", "content": "hello"}])
            self.assertFalse(payload["stream"])
            with self.assertRaises(KeyError):
                measure_request("localhost", 123, "model", "hello", 10, 5, system_prompt="system")

    def test_cache_policy_controls_process_reuse(self):
        for reuse, process_count in [(False, 3), (True, 1)]:
            started = []
            config = replace(self.config, allow_prefix_cache=reuse, warmup=1, iter_cooldown=0)

            @contextmanager
            def server(*args):
                started.append(1)
                proc = Mock()
                proc.poll.return_value = None
                yield "model", proc, MagicMock()

            def request(host, port, model, prompt, limit, timeout, system_prompt):
                return RequestResult(0, 20, limit, 100, "length", prompt)

            with patch("bench.backends.http_server._ready_server", server), redirect_stdout(StringIO()):
                summary = run_server("test", config, [], {}, request)
            self.assertEqual(len(started), process_count)
            self.assertEqual([r.iteration for r in summary.runs], [1, 2])

    def test_cli_exports_partial_status_and_withholds_speedup(self):
        adapters = {}
        for name, rows in [("opengp", self.rows[:1]), ("llama_cpp", self.rows)]:
            adapters[name] = Mock()
            adapters[name].run.return_value = summarize_runs(name, rows)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            model = Path(directory) / "model.gguf"
            model.touch()
            report = Path(directory) / "report.json"
            with patch("bench.runner.get_backend", side_effect=adapters.get):
                status = main(["-b", "opengp,llama_cpp", "-n", "2", "-t", "10",
                               "-m", str(model), "--backend-cooldown", "0", "--json-out", str(report)])
            data = json.loads(report.read_text())
        self.assertEqual(status, 1)
        self.assertEqual(data["results"][0]["status"], "partial")
        self.assertIsNone(data["comparisons"][0]["request_speedup"])
        self.assertIn("2", data["comparisons"][0]["excluded"])
