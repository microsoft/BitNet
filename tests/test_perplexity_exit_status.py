import csv
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from utils import test_perplexity


class PerplexityExitStatusTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.model = root / "input.gguf"
        self.model.touch()
        self.data = root / "data"
        self.data.mkdir()
        self.csv = root / "results.csv"
        self.args = [
            "test_perplexity.py",
            "--model",
            str(self.model),
            "--data-dir",
            str(self.data),
            "--output-dir",
            str(root),
            "--csv-output",
            str(self.csv),
            "--llama-perplexity",
            sys.executable,
            "--quantize-bin",
            sys.executable,
        ]

    def run_cli(self, *outputs, datasets=None):
        for i in range(len(outputs) if datasets is None else datasets):
            folder = self.data / str(i)
            folder.mkdir()
            (folder / "test.txt").write_text("test", encoding="utf-8")
        runner = patch.object(subprocess, "run", side_effect=outputs)
        argv = patch.object(sys, "argv", self.args)
        with runner, argv, redirect_stdout(io.StringIO()):
            return test_perplexity.main()

    def test_no_datasets(self):
        self.assertEqual(self.run_cli(), 1)

    def test_all_successful(self):
        self.assertEqual(
            self.run_cli(subprocess.CompletedProcess([], 0, "PPL = 9", "")), 0
        )

    def test_partial_results_are_still_saved(self):
        status = self.run_cli(
            subprocess.CompletedProcess([], 2, "", "failed"),
            subprocess.CompletedProcess([], 0, "no metric", ""),
            subprocess.CompletedProcess([], 0, "PPL = 9", ""),
        )
        with self.csv.open() as stream:
            self.assertEqual(
                [r["status"] for r in csv.DictReader(stream)],
                ["failed", "parse_error", "success"],
            )
        self.assertEqual(status, 1)

    def test_skipped_embedding_is_not_success(self):
        self.args.append("--test-embeddings")
        success = subprocess.CompletedProcess([], 0, "PPL = 9", "")
        with patch.object(
            test_perplexity.PerplexityTester,
            "quantize_embedding",
            side_effect=[None] + [self.model] * 7,
        ):
            status = self.run_cli(*([success] * 7), datasets=1)
        with self.csv.open() as stream:
            self.assertEqual(
                [r["status"] for r in csv.DictReader(stream)], ["success"] * 7
            )
        self.assertEqual(status, 1)
