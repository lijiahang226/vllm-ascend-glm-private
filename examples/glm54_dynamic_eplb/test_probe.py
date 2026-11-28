# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Run directly with Python; loopback HTTP and synthetic logs, never real weights."""

import json
import subprocess
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

PROBE = Path(__file__).with_name("probe.py")
COMMIT = "(Worker pid=42) INFO [patch_eplb.py:691] Ascend async EPLB cycle committed: model="
FULL = " mean=1.4000->1.1000 p95=1.6000->1.2000 changed_layers=2 rank_transfers=4 cross_node_transfers=1"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/completions" or p["temperature"] != 0 or p["seed"] != 0 or not p["ignore_eos"]:
            self.send_error(400)
            return
        count = p["max_tokens"]
        choice = {"finish_reason": "length"}
        if "logprobs" in p and p["logprobs"] == 1 and p["return_token_ids"]:
            choice.update(token_ids=list(range(count)), logprobs={"token_logprobs": [-1.25] * count})
        data = {"model": p["model"], "choices": [choice], "usage": {"completion_tokens": count}}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, *args):
        pass


class TestProbe(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cli(self, *args, rc=0):
        result = subprocess.run(
            [sys.executable, "-B", str(PROBE), *map(str, args)], capture_output=True, text=True, timeout=20
        )
        self.assertEqual(result.returncode, rc, result.stdout + result.stderr)
        return json.loads(result.stdout) if rc != 2 else result.stderr

    def test_http_traffic_capture_and_compare(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = Thread(target=server.serve_forever, daemon=True)
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}/v1"
        load = self.cli("traffic", "--base-url", base, "--requests", 4, "--concurrency", 2, "--max-tokens", 3)
        self.assertEqual(load["completion_tokens"], 12)
        off, on = self.root / "off.json", self.root / "on.json"
        for mode, path in (("off", off), ("on", on)):
            self.cli("capture", "--mode", mode, "--base-url", base, "--output", path)
        args = ("compare", "--off", off, "--on", on, "--atol", 0.125)
        self.assertEqual(self.cli(*args)["compared_logprobs"], 32)
        self.assertIn("refusing to overwrite", self.cli("capture", "--mode", "on", "--output", off, rc=2))
        data = json.loads(on.read_text(encoding="utf-8"))
        data["samples"][0]["logprobs"][0] -= 0.25
        data["samples"][1]["token_ids"][1] += 1
        on.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(len(self.cli(*args, rc=1)["failures"]), 2)
        data["samples"][0]["logprobs"][0] = float("nan")
        on.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("invalid selected-token", self.cli(*args, rc=2))
        self.assertIn("HTTP 400", self.cli("traffic", "--base-url", base + "/other/v1", "--requests", 1, rc=2))

    def test_absent_skipped_plan_and_uncounted_commit_never_pass(self):
        log = self.root / "worker.log"
        log.write_text(
            "Ascend EPLB selected torch_gloo\nSTAIR no change, skipped\nEPLB planned rank_transfers=4\n"
            + COMMIT
            + "GLM\n"
            + COMMIT
            + "GLM rank_transfers=0\n",
            encoding="utf-8",
        )
        report = self.cli("evidence", log, rc=1)
        self.assertEqual(
            report["matched_lines"], {"skip_hint": 1, "plan_hint": 1, "committed_no_rank_transfer_proof": 2}
        )

    def test_only_completed_cross_rank_and_cross_node_count(self):
        log = self.root / "worker.log"
        log.write_text(COMMIT + "GLM rank_transfers=2\n", encoding="utf-8")
        self.assertEqual(self.cli("evidence", log)["models"], ["GLM"])
        self.cli("evidence", "--require-cross-node", log, rc=1)
        log.write_text(COMMIT + "GLM" + FULL + "\n", encoding="utf-8")
        diag = self.cli("evidence", "--require-cross-node", log)
        self.assertEqual(diag["first_example"]["committed_cross_node"]["line"], 1)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(COMMIT + "other" + FULL + "\n")
        self.cli("evidence", log, rc=1)
        self.cli("evidence", "--log-model", "GLM", log)

    def test_malformed_and_unrelated_messages(self):
        log = self.root / "worker.log"
        log.write_text(
            "Expected "
            + COMMIT.split("] ")[1]
            + "GLM"
            + FULL
            + "\n"
            + COMMIT
            + "GLM"
            + FULL.replace("transfers=1", "transfers=99")
            + "\n"
            + "HIXL EPLB transfer: requests=4 bytes=123 layers=4\n",
            encoding="utf-8",
        )
        self.assertEqual(
            self.cli("evidence", log, rc=1)["matched_lines"], {"unrecognized_commit_line": 1, "invalid_counts": 1}
        )


if __name__ == "__main__":
    unittest.main()
