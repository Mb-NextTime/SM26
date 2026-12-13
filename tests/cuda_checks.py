"""Explicit CUDA checks for an LSF GPU allocation, outside test_*.py discovery."""

import json
import math
import os
import unittest

from mpi_checks import DistributedChecks
from test_wave import reject_constant


class CudaChecks(DistributedChecks):
    mode = "cuda"
    threads = 1

    @classmethod
    def setUpClass(cls) -> None:
        ranks = os.environ.get("STAGE4_RANKS", "1")
        if ranks not in ("1", "2"):
            raise AssertionError("STAGE4_RANKS must be 1 or 2, got " + repr(ranks))
        cls.max_ranks = int(ranks)
        super().setUpClass()

    def invoke(self, mode, args, ranks=1, timeout=30):
        result = super().invoke(mode, args, ranks, timeout)
        if mode != self.mode or result.returncode != 0:
            return result

        diagnostics = []
        for line in result.stderr.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("mode") == self.mode:
                diagnostics.append(record)
        self.assertEqual(len(diagnostics), 1, result.stderr)
        record = diagnostics[0]
        self.assertEqual(record["ranks"], ranks)
        devices = record["devices"]
        self.assertIsInstance(devices, list)
        self.assertEqual(len(devices), ranks)
        pci_ids = set()
        for device in devices:
            pci_id = device["pci_bus_id"]
            self.assertIsInstance(pci_id, str)
            self.assertTrue(pci_id.strip(), device)
            pci_ids.add(pci_id.strip().lower())
        self.assertEqual(len(pci_ids), ranks, devices)

        stdout_lines = result.stdout.splitlines()
        self.assertTrue(stdout_lines, result.stderr)
        report = json.loads(stdout_lines[-1], parse_constant=reject_constant)
        timings = record["timings"]
        self.assertEqual(timings["compute_s"], report["time_s"])
        halo = timings["mpi_halo_s"]
        self.assertTrue(math.isfinite(halo))
        self.assertGreaterEqual(halo, 0.0)
        if ranks == 1 or report["steps"] == 0:
            self.assertEqual(halo, 0.0)
        return result

    def test_startup_and_transitions(self) -> None:
        for ranks in range(1, self.max_ranks + 1):
            cases = ((ranks + 2, (0, 1, 7)), (17, (0, 1, 7)), (35, (2,)))
            for n, step_counts in cases:
                for steps in step_counts:
                    with self.subTest(ranks=ranks, n=n, steps=steps):
                        self.check_serial_agreement(n, steps, ranks)

    def test_explicit_dt(self) -> None:
        for ranks in range(1, self.max_ranks + 1):
            with self.subTest(ranks=ranks):
                report = self.check_serial_agreement(9, 14, ranks, dt=0.06)
                self.assertGreater(report["error_max_time"], 2 * report["error_final"])

    def check_serial_agreement(self, n: int, steps: int, ranks: int, dt=None) -> dict:
        _, serial, serial_trace = self.solve("seq", n, steps, dt=dt)
        report, cuda, cuda_trace = self.solve(self.mode, n, steps, ranks, dt=dt)
        self.assertEqual(report["dims"], [ranks, 1, 1])
        for step, ((time, error), (ref_time, ref_error)) in enumerate(
            zip(cuda_trace, serial_trace)
        ):
            self.assertTrue(
                math.isclose(time, ref_time, rel_tol=2e-15, abs_tol=0.0),
                (step, time, ref_time),
            )
            self.assertAlmostEqual(error, ref_error, delta=3e-12, msg=str(step))
        for index, (actual, reference) in enumerate(zip(cuda, serial)):
            self.assertAlmostEqual(actual, reference, delta=3e-12, msg=str(index))
        return report


if __name__ == "__main__":
    unittest.main()
