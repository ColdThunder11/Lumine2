"""CPU fixtures for the NVFP4 preset and native smoke failure handling."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

SERVER = Path(__file__).resolve().parents[1]
GIT_BASH = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
BASH = str(GIT_BASH) if sys.platform == "win32" and GIT_BASH.exists() else shutil.which("bash")
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

from sash import config
from sash.check_install import _run_native_nvfp4_smoke

PRESET = {
    "NVFP4_MODE": "auto", "NVFP4_VRAM_BUDGET_GIB": "0",
    "PINNED_EMBED_OFFLOAD": "1", "KV_CACHE_DTYPE": "fp8",
    "PREFILL_CHUNK": "512", "FUSED_FP8_DECODE": "1",
}
CONTEXT_SETTINGS = ("MAX_LEN", "MTP_KV_LEN", "ACTION_WINDOW_FRAMES",
                    "REASONING_HISTORY_ROUNDS", "FORCE_THINKING_STEPS")


class NVFP4ConfigTests(unittest.TestCase):
    def test_global_defaults_do_not_opt_into_a_vram_budget(self):
        self.assertEqual(config.get_float("NVFP4_VRAM_BUDGET_GIB", environ={}), 0)
        self.assertEqual(config.get_str("NVFP4_MODE", environ={}), "auto")
        self.assertEqual(config.get_int("PREFILL_CHUNK", environ={}), 2048)
        config.validate(PRESET)

    def test_mode_budget_and_prefill_validation(self):
        for env in ({"NVFP4_MODE": "bogus"}, {"NVFP4_VRAM_BUDGET_GIB": "-1"},
                    {"NVFP4_VRAM_BUDGET_GIB": "nan"}, {"NVFP4_VRAM_BUDGET_GIB": "inf"},
                    {"PREFILL_CHUNK": "0"}, {"PREFILL_CHUNK": "-1"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                config.validate(env)
        for mode in ("auto", "native", "w4a16", "reference"):
            config.validate({"NVFP4_MODE": mode, "NVFP4_VRAM_BUDGET_GIB": "8.5"})


class NativeNVFP4SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        # Load comparison's lazy DTensor imports before mocking tensor constructors.
        torch.testing.assert_close(torch.tensor(0), torch.tensor(0))

    def setUp(self):
        self.environment = patch.dict(os.environ, {"NVFP4_MODE": "native", "NVFP4_VRAM_BUDGET_GIB": "0"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.arch = types.SimpleNamespace(supports_nvfp4=True, arch_name="sm120", capability=(12, 0))

    def run_cpu_fixture(self, *, error=None, wrong_output=False, sync_error=None):
        import torch
        backend = types.ModuleType("sash.kernels.nvfp4")
        backend.prepare_nvfp4_weight = Mock(return_value=object())
        backend.nvfp4_linear = Mock(side_effect=error, return_value=torch.full(
            (4, 128), 0.0 if wrong_output else 128.0, dtype=torch.bfloat16))
        full, ones = torch.full, torch.ones
        def cpu_full(*args, **kwargs):
            kwargs.pop("device", None)
            return full(*args, **kwargs)
        def cpu_ones(*args, **kwargs):
            kwargs.pop("device", None)
            # CPU float8 fill kernels are not present in every supported torch build.
            dtype = kwargs.pop("dtype")
            return ones(*args, **kwargs).to(dtype)
        with (patch.dict(sys.modules, {"sash.kernels.nvfp4": backend}),
              patch.object(torch, "full", side_effect=cpu_full),
              patch.object(torch, "ones", side_effect=cpu_ones),
              patch.object(torch.cuda, "synchronize", side_effect=sync_error)):
            result = _run_native_nvfp4_smoke(self.arch)
        return result, backend

    def test_tiny_synthetic_probe_explicitly_calls_native(self):
        import torch
        result, backend = self.run_cpu_fixture()
        self.assertEqual(result["status"], "passed")
        packed, scale, global_scale = backend.prepare_nvfp4_weight.call_args.args
        self.assertEqual(tuple(packed.shape), (128, 64))
        self.assertTrue(torch.all(packed == 0x22))
        self.assertEqual(tuple(scale.shape), (128, 8))
        self.assertTrue(torch.all(scale.view(torch.float8_e4m3fn).float() == 1))
        self.assertEqual(global_scale.item(), 1)
        self.assertEqual(backend.nvfp4_linear.call_args.kwargs, {"mode": "native"})
        self.assertEqual(tuple(backend.nvfp4_linear.call_args.args[0].shape), (4, 128))

    def test_kernel_errors_and_incorrect_output_cannot_pass(self):
        for kwargs, message in (({"error": RuntimeError("probe unavailable")}, "probe unavailable"),
                                ({"wrong_output": True}, "not equal"),
                                ({"sync_error": RuntimeError("async launch failure")}, "async launch failure")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(RuntimeError, message):
                self.run_cpu_fixture(**kwargs)

    def test_optional_backend_import_failure_is_reported(self):
        with patch.dict(sys.modules, {"sash.kernels.nvfp4": None}):
            with self.assertRaisesRegex(RuntimeError, "Native NVFP4 probe/kernel failed.*ModuleNotFoundError"):
                _run_native_nvfp4_smoke(self.arch)

    def test_reference_mode_skips_without_importing_backend(self):
        with (patch.dict(os.environ, {"NVFP4_MODE": "reference"}),
              patch.dict(sys.modules, {"sash.kernels.nvfp4": None})):
            result = _run_native_nvfp4_smoke(self.arch)
        self.assertEqual(result["status"], "skipped")
        self.assertIn("reference", result["reason"])

    def test_unsupported_gpu_diagnostic_and_explicit_budget_failure(self):
        self.arch.supports_nvfp4 = False
        self.arch.arch_name = "sm90"
        self.arch.capability = (9, 0)
        result = _run_native_nvfp4_smoke(self.arch)
        self.assertEqual(result["status"], "skipped")
        self.assertIn("requires NVIDIA SM120; found sm90", result["reason"])
        with patch.dict(os.environ, {"NVFP4_VRAM_BUDGET_GIB": "9"}):
            with self.assertRaisesRegex(RuntimeError, "requires NVIDIA SM120"):
                _run_native_nvfp4_smoke(self.arch)


class NVFP4LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "server space ' 中文"
        self.root.mkdir()
        for name in ("start_nvfp4.sh", "start_nvfp4.ps1"):
            shutil.copy2(SERVER / name, self.root / name)
        self.log = self.root / "calls.json"
        self.env = {k: v for k, v in os.environ.items() if k not in PRESET and k not in CONTEXT_SETTINGS}
        self.env.update(CALL_LOG=str(self.log), CAPTURE_PYTHON=Path(sys.executable).as_posix())
        (self.root / "start.sh").write_text(
            '#!/usr/bin/env bash\n"$CAPTURE_PYTHON" -c '
            "'import json, os, sys; from pathlib import Path; "
            'Path(os.environ["CALL_LOG"]).write_text(json.dumps({'
            '"args":sys.argv[1:],"env":dict(os.environ)}))' + "' \"$@\"\n"
            'exit "${STUB_EXIT:-0}"\n', encoding="utf-8")
        names = ",".join("'" + name + "'" for name in (*PRESET, *CONTEXT_SETTINGS))
        (self.root / "start.ps1").write_text(
            "[CmdletBinding()]\nparam([string]$ModelPath,[string]$ServerHost,[int]$Port,"
            "[Parameter(ValueFromRemainingArguments=$true)][string[]]$ServerArgs=@())\n"
            "$values=@{}\nforeach($name in @(" + names + ")) {"
            "$values[$name]=[Environment]::GetEnvironmentVariable($name)}\n"
            "@{args=$ServerArgs;env=$values;model=$ModelPath;host=$ServerHost;port=$Port} | "
            "ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 -LiteralPath $env:CALL_LOG\n"
            "if($env:STUB_EXIT) { exit [int]$env:STUB_EXIT }\n", encoding="utf-8")

    def call(self, command, **env):
        result = subprocess.run(command, cwd=self.root.parent, env=dict(self.env, **env),
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, int(env.get("STUB_EXIT", 0)), (result.stdout, result.stderr))
        return json.loads(self.log.read_text(encoding="utf-8-sig"))

    @unittest.skipUnless(BASH, "Bash required")
    def test_bash_defaults_overrides_arguments_and_exit_status(self):
        command = [BASH, (self.root / "start_nvfp4.sh").as_posix(), "--port", "8111",
                   "--run-note", "a note ' 中文", "--action-window-frames", "4"]
        result = self.call(command)
        self.assertEqual({k: result["env"][k] for k in PRESET}, PRESET)
        self.assertTrue(all(k not in result["env"] for k in CONTEXT_SETTINGS))
        self.assertEqual(result["args"], command[2:])
        overrides = dict(zip(PRESET, ("reference", "8.5", "0", "bf16", "256", "0")))
        overrides.update(dict(zip(CONTEXT_SETTINGS, ("262144", "32768", "150", "20", "150"))))
        result = self.call(command, **overrides, STUB_EXIT="17")
        self.assertEqual({k: result["env"][k] for k in overrides}, overrides)
        self.assertEqual(result["args"], command[2:])

    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell required")
    def test_powershell_defaults_overrides_arguments_and_exit_status(self):
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(self.root / "start_nvfp4.ps1"), "-ModelPath", "D:\\model space ' 中文",
                   "-ServerHost", "127.0.0.1", "-Port", "8111", "--no-reasoning", "--kv-window", "8192"]
        result = self.call(command)
        self.assertEqual(result["env"], {**PRESET, **dict.fromkeys(CONTEXT_SETTINGS)})
        self.assertEqual(result["model"], "D:\\model space ' 中文")
        self.assertEqual((result["host"], result["port"]), ("127.0.0.1", 8111))
        self.assertEqual(result["args"], ["--no-reasoning", "--kv-window", "8192"])
        overrides = dict(zip(PRESET, ("reference", "8.5", "0", "bf16", "256", "0")))
        overrides.update(dict(zip(CONTEXT_SETTINGS, ("262144", "32768", "150", "20", "150"))))
        result = self.call(command, **overrides, STUB_EXIT="17")
        self.assertEqual(result["env"], overrides)


if __name__ == "__main__":
    unittest.main()
