import unittest
from unittest.mock import Mock, patch
import restore_runtime as runtime


class RuntimeTests(unittest.TestCase):
    def test_execution_failure_retries_on_cpu_and_updates_diagnostics(self):
        gpu = Mock()
        gpu.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        gpu.run.side_effect = RuntimeError("GPU unavailable")
        cpu = Mock()
        cpu.run.return_value = [42]
        with patch.dict(runtime._devices, {}, clear=True), patch.object(runtime, "_note", ""), \
             patch.object(runtime.ort, "InferenceSession", return_value=cpu) as factory:
            session = runtime.ManagedSession(gpu, "test.onnx", None)
            self.assertEqual(session.run(None, {"x": 1}), [42])
            self.assertEqual(runtime.diagnostics()["devices"]["test.onnx"], "CPU")
            self.assertIn("GPU unavailable", runtime.diagnostics()["note"])
            self.assertEqual(session.run(None, {"x": 2}), [42])
            factory.assert_called_once()
            gpu.run.assert_called_once()

    def test_cpu_failure_propagates(self):
        cpu = Mock()
        cpu.get_providers.return_value = ["CPUExecutionProvider"]
        cpu.run.side_effect = ValueError("invalid input")
        with self.assertRaisesRegex(ValueError, "invalid input"):
            runtime.ManagedSession(cpu, "test.onnx", None).run(None, {})
