"""Integration tests of compiled solvers; no Python stencil implementation.

WAVE_TEST_MODE: available (default), serial, omp, mpi, all.
omp selects seq+omp; mpi selects seq+mpi+hybrid; all selects every backend.
MPIEXEC and MPIEXEC_FLAGS are shell-tokenized, never executed through a shell.
Requires Python 3.6 or newer.
WAVE_TEST_PROFILE=full (default) retains the complete matrix; bounded limits
successful runs to N<=33, steps<=40, ranks<=5 and hybrid workers<=6.
Both profiles use the same numerical oracles, assertions and mode selection.
"""

import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (1.0, 2.0, 3.0)
MODES = {
    "available": {"seq", "omp", "mpi", "hybrid"},
    "serial": {"seq"},
    "omp": {"seq", "omp"},
    "mpi": {"seq", "mpi", "hybrid"},
    "all": {"seq", "omp", "mpi", "hybrid"},
}


def amplitude(n: int, lengths: Sequence[float], dt: float, step: int) -> float:
    """Closed-form discrete eigenmode, including the half-Laplacian start."""
    eigenvalue = (
        4.0
        * math.sin(math.pi / (2 * (n - 1))) ** 2
        * sum(((n - 1) / length) ** 2 for length in lengths)
    )
    theta = 2.0 * math.asin(dt * math.sqrt(eigenvalue) / 2.0)
    return math.cos(step * theta)


def shape(n: int, i: int, j: int, k: int) -> float:
    if min(i, j, k) == 0 or max(i, j, k) == n - 1:
        return 0.0
    return (
        math.sin(math.pi * i / (n - 1))
        * math.sin(math.pi * j / (n - 1))
        * math.sin(math.pi * k / (n - 1))
    )


def expected_errors(
    n: int, lengths: Sequence[float], dt: float, steps: int
) -> Tuple[float, float]:
    omega = math.pi * math.sqrt(sum(1.0 / length**2 for length in lengths))
    peak = max(math.sin(math.pi * i / (n - 1)) for i in range(n)) ** 3
    errors = [
        peak * abs(amplitude(n, lengths, dt, step) - math.cos(omega * dt * step))
        for step in range(steps + 1)
    ]
    return errors[-1], max(errors)


def reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON constant: " + value)


class ExecutableCase(unittest.TestCase):
    backend = ""

    @classmethod
    def setUpClass(cls) -> None:
        if not cls.backend:
            raise unittest.SkipTest("abstract executable fixture")
        cls.profile = os.environ.get("WAVE_TEST_PROFILE", "full")
        if cls.profile not in ("full", "bounded"):
            raise AssertionError("Unknown WAVE_TEST_PROFILE: " + cls.profile)
        mode = os.environ.get("WAVE_TEST_MODE", "available")
        if mode not in MODES:
            raise AssertionError("Unknown WAVE_TEST_MODE: " + mode)
        if cls.backend not in MODES[mode]:
            raise unittest.SkipTest(cls.backend + " not selected by " + mode)
        cls.executable = ROOT / "build" / ("wave_" + cls.backend)
        cls.launcher = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
        cls.launch_flags = shlex.split(os.environ.get("MPIEXEC_FLAGS", ""))
        missing = []
        if not cls.executable.is_file() or not os.access(cls.executable, os.X_OK):
            missing.append(str(cls.executable))
        if cls.backend in ("omp", "mpi", "hybrid"):
            baseline = ROOT / "build" / "wave_seq"
            if not baseline.is_file() or not os.access(baseline, os.X_OK):
                missing.append("serial comparison baseline " + str(baseline))
        if cls.backend == "hybrid":
            baseline = ROOT / "build" / "wave_mpi"
            if not baseline.is_file() or not os.access(baseline, os.X_OK):
                missing.append("MPI comparison baseline " + str(baseline))
        if cls.backend in ("mpi", "hybrid") and (
            not cls.launcher or shutil.which(cls.launcher[0]) is None
        ):
            missing.append("MPI launcher " + repr(cls.launcher))
        if missing:
            message = cls.backend + " unavailable: " + ", ".join(missing)
            if mode == "available":
                raise unittest.SkipTest(message)
            raise AssertionError(message + " (strict selected mode)")

    def invoke(
        self, args: Sequence[str], ranks: int = 1, threads: int = 1
    ) -> subprocess.CompletedProcess:
        command = [str(self.executable), *args]
        if self.backend in ("mpi", "hybrid"):
            command = [*self.launcher, *self.launch_flags, "-n", str(ranks), *command]
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            universal_newlines=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate(timeout=5)
                self.fail("Timed out (possible MPI deadlock): " + repr(command))
            return subprocess.CompletedProcess(
                command, process.returncode, stdout, stderr
            )

    def solve(
        self,
        n: int = 9,
        steps: int = 20,
        lengths: Sequence[float] = LENGTHS,
        dt: Optional[float] = None,
        ranks: int = 1,
        threads: int = 1,
        dims: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[Dict[str, Any], List[float]]:
        """Run an expected-success case, enforcing bounded limits before launch."""
        if self.profile == "bounded":
            self.assertLessEqual(n, 33, "bounded N limit")
            self.assertLessEqual(steps, 40, "bounded steps limit")
            self.assertLessEqual(ranks, 5, "bounded ranks limit")
            if self.backend == "hybrid":
                self.assertLessEqual(ranks * threads, 6, "bounded hybrid worker limit")
        with tempfile.TemporaryDirectory(prefix="wave-test-") as directory:
            dump = Path(directory) / "field.json"
            args = ["--n", str(n), "--steps", str(steps)]
            for option, length in zip(("--lx", "--ly", "--lz"), lengths):
                args.extend((option, str(length)))
            if dt is not None:
                args.extend(("--dt", str(dt)))
            if dims is not None:
                args.extend(("--dims", *(str(d) for d in dims)))
            args.extend(("--dump", str(dump)))
            result = self.invoke(args, ranks, threads)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            lines = result.stdout.strip().splitlines()
            self.assertEqual(
                len(lines), 1, "Only root may emit one JSON line: " + result.stdout
            )
            report = json.loads(lines[0], parse_constant=reject_constant)
            self.assertTrue(dump.is_file(), "Missing requested dump")
            field = json.loads(dump.read_text(), parse_constant=reject_constant)
        self.assertEqual(field["n"], n)
        values = field["values"]
        self.assertEqual(len(values), n**3)
        self.check_report(report, n, steps, lengths, dt, ranks, threads, dims)
        self.check_field(values, n, lengths, report["dt"], steps)
        return report, values

    def check_report(
        self,
        report: Dict[str, Any],
        n: int,
        steps: int,
        lengths: Sequence[float],
        dt: Optional[float],
        ranks: int,
        threads: int,
        dims: Optional[Tuple[int, int, int]],
    ) -> None:
        required = {
            "variant",
            "mode",
            "n",
            "intervals",
            "interior",
            "lengths",
            "h",
            "dt",
            "steps",
            "t_final",
            "ranks",
            "dims",
            "threads",
            "time_s",
            "error_final",
            "error_max_time",
            "timing_scope",
        }
        self.assertFalse(required - report.keys(), "Missing output keys")
        for key, value in (
            ("variant", 1),
            ("mode", self.backend),
            ("n", n),
            ("intervals", n - 1),
            ("interior", n - 2),
            ("steps", steps),
            ("ranks", ranks),
            ("threads", threads),
        ):
            self.assertEqual(report[key], value, key)
        self.assertEqual(report["lengths"], list(lengths))
        for actual, length in zip(report["h"], lengths):
            self.assertAlmostEqual(actual, length / (n - 1), delta=1e-14)
        self.assertEqual(len(report["h"]), 3)
        expected_dt = (
            dt
            if dt is not None
            else 0.8 / math.sqrt(sum(((n - 1) / length) ** 2 for length in lengths))
        )
        self.assertAlmostEqual(report["dt"], expected_dt, delta=1e-14)
        self.assertAlmostEqual(report["t_final"], steps * expected_dt, delta=1e-12)
        self.assertEqual(len(report["dims"]), 3)
        self.assertEqual(
            report["dims"][0] * report["dims"][1] * report["dims"][2], ranks
        )
        self.assertTrue(all(1 <= d <= n - 2 for d in report["dims"]))
        if dims is not None:
            self.assertEqual(report["dims"], list(dims))
        self.assertIsInstance(report["timing_scope"], str)
        self.assertTrue(report["timing_scope"])
        for key in ("time_s", "error_final", "error_max_time"):
            self.assertTrue(math.isfinite(report[key]), key)
            self.assertGreaterEqual(report[key], 0.0, key)
        final, maximum = expected_errors(n, lengths, expected_dt, steps)
        self.assertAlmostEqual(report["error_final"], final, delta=3e-11)
        self.assertAlmostEqual(report["error_max_time"], maximum, delta=3e-11)

    def check_field(
        self,
        values: Sequence[float],
        n: int,
        lengths: Sequence[float],
        dt: float,
        steps: int,
    ) -> None:
        factor = amplitude(n, lengths, dt, steps)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    actual = values[(i * n + j) * n + k]
                    self.assertTrue(math.isfinite(actual))
                    phi = shape(n, i, j, k)
                    if phi == 0.0:
                        self.assertEqual(actual, 0.0, (i, j, k))
                    else:
                        self.assertAlmostEqual(
                            actual, phi * factor, delta=3e-11, msg=str((i, j, k))
                        )

    def reject(self, args: Sequence[str], ranks: int = 1) -> None:
        result = self.invoke(args, ranks=ranks)
        self.assertNotEqual(
            result.returncode, 0, "Accepted invalid input: " + repr(args)
        )
        self.assertTrue(
            (result.stderr + result.stdout).strip(), "Missing error diagnostic"
        )


class SequentialTests(ExecutableCase):
    backend = "seq"

    def test_initial_first_second_and_twenty_whole_fields(self) -> None:
        for steps in (0, 1, 2, 20):
            with self.subTest(steps=steps):
                self.solve(n=10, steps=steps)

    def test_minimal_domain(self) -> None:
        self.solve(n=3, steps=20)

    def test_final_error_is_not_maximum_over_time(self) -> None:
        if self.profile == "bounded":
            n, steps, dt = 10, 14, 0.06
        else:
            n, dt = 10, 0.025
            steps = next(
                k
                for k in range(20, 301)
                if expected_errors(n, LENGTHS, dt, k)[0]
                < 0.35 * expected_errors(n, LENGTHS, dt, k)[1]
            )
        report, _ = self.solve(n=n, dt=dt, steps=steps)
        self.assertGreater(report["error_max_time"], report["error_final"] * 2)

    def test_fixed_time_second_order(self) -> None:
        errors = []
        final_time = 0.25 if self.profile == "bounded" else 0.5
        grids = (
            ((9, 8), (17, 16), (33, 32))
            if self.profile == "bounded"
            else ((17, 32), (33, 64), (65, 128))
        )
        for n, steps in grids:
            with self.subTest(n=n):
                report, _ = self.solve(n=n, steps=steps, dt=final_time / steps)
                self.assertAlmostEqual(report["t_final"], final_time, delta=1e-14)
                errors.append(report["error_final"])
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(coarse / fine, 3.7)
            self.assertLess(coarse / fine, 4.3)

    def test_invalid_cli(self) -> None:
        cases = [
            ["--n", "2"],
            ["--n", "-3"],
            ["--n", "3.5"],
            ["--n", "999999999999999999999999"],
            ["--n", "2147483647"],
            ["--steps", "-1"],
            ["--steps", "1.5"],
            ["--steps", "999999999999999999999999"],
            ["--dt", "0"],
            ["--dt", "-0.1"],
            ["--dt", "100"],
            ["--n", "3", "--lx", "2", "--ly", "2", "--lz", "2", "--dt", "1"],
            ["--unknown", "1"],
            ["--n", "9", "--n", "9"],
            ["--steps", "1", "--steps", "1"],
            ["--n"],
            ["--dims", "1", "1", "1"],
        ]
        for option in ("--lx", "--ly", "--lz", "--dt"):
            for value in ("nan", "inf", "-inf", "1e309", "1e-9999", "no-number"):
                cases.append([option, value])
        for option in ("--lx", "--ly", "--lz"):
            for value in ("0", "-1", "1e-300"):
                cases.append([option, value])
        for args in cases:
            with self.subTest(args=args):
                self.reject(args)
        with tempfile.TemporaryDirectory(prefix="wave-invalid-") as directory:
            self.reject(
                [
                    "--n",
                    "66",
                    "--steps",
                    "0",
                    "--dump",
                    str(Path(directory) / "large.json"),
                ]
            )


class OpenMPTests(ExecutableCase):
    backend = "omp"

    def test_threads_and_serial_agreement(self) -> None:
        sequential = ROOT / "build" / "wave_seq"
        if not sequential.is_file() or not os.access(sequential, os.X_OK):
            self.fail("OpenMP comparison requires build/wave_seq")
        for threads in (1, 2, 4):
            for steps in (0, 1, 2, 20):
                with self.subTest(threads=threads, steps=steps):
                    _, values = self.solve(n=9, steps=steps, threads=threads)
                    if threads == 1:
                        original = self.executable
                        original_backend = self.backend
                        try:
                            self.executable = sequential
                            self.backend = "seq"
                            _, serial = self.solve(n=9, steps=steps)
                        finally:
                            self.executable = original
                            self.backend = original_backend
                        if not hasattr(self, "serial_fields"):
                            self.serial_fields: Dict[int, List[float]] = {}
                        self.serial_fields[steps] = serial
                    for actual, reference in zip(values, self.serial_fields[steps]):
                        self.assertAlmostEqual(actual, reference, delta=3e-12)


class DistributedChecks:
    """Shared assertions are run separately by the MPI and hybrid fixtures."""

    def reference_field(
        self: Any,
        backend: str,
        ranks: int = 1,
        dims: Optional[Tuple[int, int, int]] = None,
    ) -> List[float]:
        original_executable, original_backend = self.executable, self.backend
        try:
            self.executable = ROOT / "build" / ("wave_" + backend)
            self.backend = backend
            _, values = self.solve(n=15, steps=20, ranks=ranks, dims=dims)
            return values
        finally:
            self.executable, self.backend = original_executable, original_backend

    def test_rank_layouts_and_remainders(self: Any) -> None:
        serial = None
        layouts = [
            (1, (1, 1, 1)),
            (2, (1, 2, 1)),
            (3, (1, 1, 3)),
            (4, (2, 2, 1)),
            (5, (5, 1, 1)),
        ]
        if self.profile == "full":
            layouts.extend(
                [
                    (6, (3, 2, 1)),
                    (6, (1, 3, 2)),
                    (6, (2, 1, 3)),
                    (9, (3, 3, 1)),
                ]
            )
        for ranks, dims in layouts:
            with self.subTest(ranks=ranks, dims=dims):
                threads = 2 if self.backend == "hybrid" else 1
                if self.profile == "bounded" and ranks > 3:
                    threads = 1
                _, values = self.solve(
                    n=15,
                    steps=20,
                    ranks=ranks,
                    dims=dims,
                    threads=threads,
                )
                if ranks in (3, 5):
                    if serial is None:
                        serial = self.reference_field("seq")
                    for actual, reference in zip(values, serial):
                        self.assertAlmostEqual(actual, reference, delta=3e-12)
                    if self.backend == "hybrid":
                        mpi = self.reference_field("mpi", ranks=ranks, dims=dims)
                        for actual, reference in zip(values, mpi):
                            self.assertAlmostEqual(actual, reference, delta=3e-12)

    def test_startup_layers_and_default_topology(self: Any) -> None:
        threads = 1
        if self.backend == "hybrid":
            threads = 2 if self.profile == "bounded" else 4
        for steps in (0, 1, 2):
            with self.subTest(steps=steps):
                self.solve(
                    n=9,
                    steps=steps,
                    ranks=3,
                    threads=threads,
                )

    def test_one_cell_thickness(self: Any) -> None:
        self.solve(n=5, steps=20, ranks=3, dims=(1, 1, 3))
        self.solve(n=3, steps=2, ranks=1, dims=(1, 1, 1))

    def test_invalid_dims_and_empty_blocks_terminate(self: Any) -> None:
        cases = [
            ["--dims", "0", "1", "3"],
            ["--dims", "-1", "1", "3"],
            ["--dims", "1", "1", "2"],
            ["--dims", "1", "1"],
            ["--dims", "1", "1", "3", "--dims", "1", "1", "3"],
            ["--dims", "9999999999999999999999", "1", "1"],
            ["--n", "3", "--dims", "1", "1", "3"],
            ["--n", "3"],
        ]
        for args in cases:
            with self.subTest(args=args):
                self.reject(args, ranks=3)


class MPITests(DistributedChecks, ExecutableCase):
    backend = "mpi"


class HybridTests(DistributedChecks, ExecutableCase):
    backend = "hybrid"


if __name__ == "__main__":
    unittest.main()
