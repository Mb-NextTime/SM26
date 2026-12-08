"""Explicit MPI checks; deliberately outside test_*.py discovery (Python >=3.6)."""

import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest

from test_wave import ROOT, LENGTHS, amplitude, expected_errors, reject_constant, shape


class DistributedChecks(unittest.TestCase):
    mode = "mpi"
    threads = 1

    @classmethod
    def setUpClass(cls) -> None:
        for mode in ("seq", cls.mode):
            executable = ROOT / "build" / ("wave_" + mode)
            if not executable.is_file() or not os.access(str(executable), os.X_OK):
                raise AssertionError("Required executable missing: " + str(executable))
        cls.launcher = os.environ.get("MPIEXEC", "mpiexec")
        cls.launcher_flags = shlex.split(os.environ.get("MPIEXEC_FLAGS", ""))
        if not shutil.which(cls.launcher):
            raise AssertionError("MPI launcher not found: " + cls.launcher)

    def invoke(self, mode, args, ranks=1, timeout=30):
        command = [str(ROOT / "build" / ("wave_" + mode))] + args
        if mode != "seq":
            command = (
                [self.launcher] + self.launcher_flags + ["-n", str(ranks)] + command
            )
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS=str(self.threads), OMP_DYNAMIC="FALSE")
        return subprocess.run(
            command,
            cwd=str(ROOT),
            env=environment,
            universal_newlines=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )

    def solve(self, mode, n, steps, ranks=1, lengths=LENGTHS, dt=None):
        with tempfile.TemporaryDirectory(prefix="wave-mpi-check-") as directory:
            dump = Path(directory) / "field.json"
            args = ["--n", str(n), "--steps", str(steps), "--dump", str(dump)]
            for option, length in zip(("--lx", "--ly", "--lz"), lengths):
                args.extend((option, str(length)))
            if dt is not None:
                args.extend(("--dt", str(dt)))
            result = self.invoke(mode, args, ranks)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            lines = result.stdout.splitlines()
            self.assertEqual(len(lines), steps + 2, result.stdout)
            report = json.loads(lines[-1], parse_constant=reject_constant)
            field = json.loads(dump.read_text(), parse_constant=reject_constant)

        for key, expected in (
            ("variant", 1),
            ("mode", mode),
            ("n", n),
            ("intervals", n - 1),
            ("interior", n - 2),
            ("steps", steps),
            ("threads", 1 if mode == "seq" else self.threads),
            ("lengths", list(lengths)),
            ("ranks", ranks),
        ):
            self.assertEqual(report[key], expected, key)
        dims = report["dims"]
        self.assertEqual(len(dims), 3)
        for dimension in dims:
            self.assertIsInstance(dimension, int)
            self.assertGreater(dimension, 0)
            self.assertLessEqual(dimension, n - 2)
        self.assertEqual(dims[0] * dims[1] * dims[2], ranks)
        expected_dt = (
            dt
            if dt is not None
            else 0.8 / math.sqrt(sum(((n - 1) / length) ** 2 for length in lengths))
        )
        self.assertAlmostEqual(report["dt"], expected_dt, delta=1e-14)
        self.assertEqual(len(report["h"]), 3)
        for actual, length in zip(report["h"], lengths):
            self.assertAlmostEqual(actual, length / (n - 1), delta=1e-14)
        for key in ("time_s", "error_final", "error_max_time", "t_final"):
            self.assertTrue(math.isfinite(report[key]), key)
            self.assertGreaterEqual(report[key], 0.0, key)
        if steps == 0:
            self.assertEqual(report["time_s"], 0.0)
        trace = []
        errors = expected_errors(n, lengths, expected_dt, steps)
        for step, line in enumerate(lines[:-1]):
            match = re.fullmatch(r"step=(\d+) t=(\S+) error=(\S+)", line)
            self.assertIsNotNone(match, line)
            self.assertEqual(int(match.group(1)), step)
            time, error = float(match.group(2)), float(match.group(3))
            self.assertTrue(math.isfinite(time), line)
            self.assertTrue(math.isfinite(error), line)
            self.assertGreaterEqual(error, 0.0, line)
            self.assertEqual(time, step * report["dt"])
            self.assertAlmostEqual(error, errors[step], delta=3e-11, msg=line)
            trace.append((time, error))
        self.assertEqual(trace[0], (0.0, 0.0))
        self.assertEqual(report["t_final"], trace[-1][0])
        self.assertEqual(report["error_final"], trace[-1][1])
        self.assertEqual(report["error_max_time"], max(error for _, error in trace))

        self.assertEqual(field["n"], n)
        values = field["values"]
        self.assertEqual(len(values), n**3)
        factor = amplitude(n, lengths, expected_dt, steps)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    actual = values[(i * n + j) * n + k]
                    self.assertTrue(math.isfinite(actual))
                    if min(i, j, k) == 0 or max(i, j, k) == n - 1:
                        self.assertEqual(actual, 0.0, (i, j, k))
                    else:
                        point = tuple(
                            index * length / (n - 1)
                            for index, length in zip((i, j, k), lengths)
                        )
                        self.assertAlmostEqual(
                            actual,
                            factor * shape(*point, lengths),
                            delta=3e-11,
                            msg=str((i, j, k)),
                        )
        return report, values, trace


class MPIChecks(DistributedChecks):
    def test_ranks_uneven_domains_and_startup(self):
        for n in (7, 8, 9):
            for steps in (0, 1, 6):
                _, serial, serial_trace = self.solve("seq", n, steps)
                for ranks in (1, 2, 3, 4):
                    with self.subTest(n=n, steps=steps, ranks=ranks):
                        _, parallel, trace = self.solve("mpi", n, steps, ranks)
                        for (time, error), (ref_time, ref_error) in zip(
                            trace, serial_trace
                        ):
                            self.assertEqual(time, ref_time)
                            self.assertAlmostEqual(error, ref_error, delta=3e-12)
                        for actual, reference in zip(parallel, serial):
                            self.assertAlmostEqual(actual, reference, delta=3e-12)

    def test_eight_ranks_all_three_halo_directions(self):
        """A 2x2x2 decomposition exercises the third halo face on uneven blocks."""
        _, serial, serial_trace = self.solve("seq", 9, 6)
        report, parallel, trace = self.solve("mpi", 9, 6, ranks=8)
        self.assertEqual(report["dims"], [2, 2, 2])
        for (time, error), (ref_time, ref_error) in zip(trace, serial_trace):
            self.assertEqual(time, ref_time)
            self.assertAlmostEqual(error, ref_error, delta=3e-12)
        for actual, reference in zip(parallel, serial):
            self.assertAlmostEqual(actual, reference, delta=3e-12)

    def test_explicit_dt_final_error_is_not_time_maximum(self):
        for ranks in (1, 2, 3, 4):
            with self.subTest(ranks=ranks):
                report, _, _ = self.solve("mpi", 9, 14, ranks, dt=0.06)
                self.assertGreater(report["error_max_time"], 2 * report["error_final"])

    def test_impossible_decomposition_rejected_without_hang(self):
        result = self.invoke("mpi", ["--n", "3", "--steps", "1"], ranks=2, timeout=15)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((result.stderr + result.stdout).strip())


class HybridChecks(DistributedChecks):
    mode = "hybrid"
    threads = 2

    def test_uneven_domains_with_multiple_ranks_and_threads(self):
        for steps in (0, 1, 6):
            with self.subTest(steps=steps):
                _, serial, serial_trace = self.solve("seq", 9, steps)
                _, parallel, trace = self.solve("hybrid", 9, steps, ranks=4)
                for (time, error), (ref_time, ref_error) in zip(trace, serial_trace):
                    self.assertEqual(time, ref_time)
                    self.assertAlmostEqual(error, ref_error, delta=3e-12)
                for actual, reference in zip(parallel, serial):
                    self.assertAlmostEqual(actual, reference, delta=3e-12)


if __name__ == "__main__":
    unittest.main(defaultTest="MPIChecks")
