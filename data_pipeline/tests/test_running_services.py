"""Worker reuse must preserve the original single-run CLI and restart behavior."""

import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from data_pipeline.label import label
from data_pipeline.services import collect


class RunningServicesTest(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.running = {"DECODE_SOCKET": "test.sock"}

    def test_collect_reuses_worker_and_ignores_completed_jobs(self):
        job = {"key": "a", "task": "libero_goal_t0", "seed": 6}

        def generate(cmd, env, **kwargs):
            self.assertIs(env, self.running)
            folder = Path(cmd[-1])
            (folder / "generation.json").write_text(json.dumps(dict(case=job)))
            (folder / "actions.npy").write_bytes(b"fixture")

        with patch("data_pipeline.services.services") as boot, patch(
            "data_pipeline.services.subprocess.run", side_effect=generate
        ) as run:
            for _ in range(2):
                collect([job], self.out, self.out, running=self.running)
            boot.assert_not_called()
            run.assert_called_once()
        self.assertEqual((self.out / "raw/a/actions.npy").read_bytes(), b"fixture")

    def test_label_reuses_socket_without_owning_its_lifetime(self):
        metadata = {"records": [{"kind": "rua", "labels": []}]}
        (self.out / "replays.json").write_text(json.dumps(metadata))
        (self.out / "stage1.jsonl").write_text("{}\n")
        with patch.dict(os.environ, ANNOTATOR="model"), patch(
            "data_pipeline.services.services"
        ) as boot, patch("data_pipeline.label.generate") as generate:
            for _ in range(2):
                label(self.out, self.out, running=self.running)
            boot.assert_not_called()
            generate.assert_called_once_with(self.out, "test.sock", metadata["records"])
        self.assertTrue((self.out / "manifest.json").exists())

    def test_forward_vllm_prefetch_options_in_both_loading_paths(self):
        def read(paths, progress, strategy, local_expert_ids=None, **kwargs):
            yield from ((p, kwargs["safetensors_prefetch_num_threads"]) for p in paths)

        loader = SimpleNamespace()
        weights = SimpleNamespace(safetensors_weights_iterator=read, _natural_sort_key=str)
        fake = SimpleNamespace(default_loader=loader, weight_utils=weights)
        with patch.dict(os.environ, THINK_MODEL="model", PARALLEL_WEIGHT_READ="1"), patch.dict(
            sys.modules, {"vllm.model_executor.model_loader": fake}
        ):
            runpy.run_module("data_pipeline.label_server")
        for strategy in ("eager", None):
            items = loader.safetensors_weights_iterator(
                ["a", "b"], False, strategy, safetensors_prefetch_num_threads=3
            )
            self.assertEqual(list(items), [("a", 3), ("b", 3)])
