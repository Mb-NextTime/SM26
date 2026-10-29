"""Compiled seq/OpenMP checks using a closed-form discrete eigenmode, not a stencil."""

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from typing import Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (1.0, 2.0, 3.0)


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


class WaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for mode in ("seq", "omp"):
            executable = ROOT / "build" / ("wave_" + mode)
            if not executable.is_file() or not os.access(str(executable), os.X_OK):
                raise AssertionError("Required executable missing: " + str(executable))

    def invoke(self, mode, args, threads=1):
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
        return subprocess.run(
            [str(ROOT / "build" / ("wave_" + mode))] + args,
            cwd=str(ROOT),
            env=environment,
            universal_newlines=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
        )

    def solve(self, mode, n=10, steps=20, lengths=LENGTHS, dt=None, threads=1):
        with tempfile.TemporaryDirectory(prefix="wave-test-") as directory:
            dump = Path(directory) / "field.json"
            args = ["--n", str(n), "--steps", str(steps), "--dump", str(dump)]
            for option, length in zip(("--lx", "--ly", "--lz"), lengths):
                args.extend((option, str(length)))
            if dt is not None:
                args.extend(("--dt", str(dt)))
            result = self.invoke(mode, args, threads)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(len(result.stdout.strip().splitlines()), 1)
            report = json.loads(result.stdout, parse_constant=reject_constant)
            field = json.loads(dump.read_text(), parse_constant=reject_constant)
        for key, value in (
            ("variant", 1),
            ("mode", mode),
            ("n", n),
            ("intervals", n - 1),
            ("interior", n - 2),
            ("steps", steps),
            ("threads", threads),
            ("lengths", list(lengths)),
            ("ranks", 1),
            ("dims", [1, 1, 1]),
        ):
            self.assertEqual(report[key], value, key)
        expected_dt = (
            dt
            if dt is not None
            else 0.8 / math.sqrt(sum(((n - 1) / length) ** 2 for length in lengths))
        )
        self.assertAlmostEqual(report["dt"], expected_dt, delta=1e-14)
        self.assertAlmostEqual(report["t_final"], steps * expected_dt, delta=1e-12)
        self.assertEqual(len(report["h"]), 3)
        for actual, length in zip(report["h"], lengths):
            self.assertAlmostEqual(actual, length / (n - 1), delta=1e-14)
        for key in ("time_s", "error_final", "error_max_time"):
            self.assertTrue(math.isfinite(report[key]), key)
            self.assertGreaterEqual(report[key], 0.0, key)
        if steps == 0:
            self.assertEqual(report["time_s"], 0.0)
        final, maximum = expected_errors(n, lengths, expected_dt, steps)
        self.assertAlmostEqual(report["error_final"], final, delta=3e-11)
        self.assertAlmostEqual(report["error_max_time"], maximum, delta=3e-11)
        self.assertEqual(field["n"], n)
        values = field["values"]
        self.assertEqual(len(values), n**3)
        factor = amplitude(n, lengths, expected_dt, steps)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    actual = values[(i * n + j) * n + k]
                    self.assertTrue(math.isfinite(actual))
                    phi = shape(n, i, j, k)
                    if phi == 0.0:
                        self.assertEqual(actual, 0.0, (i, j, k))
                    else:
                        self.assertAlmostEqual(actual, phi * factor, delta=3e-11)
        return report, values

    def test_startup_and_twenty_steps(self):
        for mode in ("seq", "omp"):
            for n in (3, 10):
                for steps in (0, 1, 2, 20):
                    with self.subTest(mode=mode, n=n, steps=steps):
                        self.solve(mode, n=n, steps=steps)

    def test_cube_pi_and_explicit_dt(self):
        for mode in ("seq", "omp"):
            with self.subTest(mode=mode):
                self.solve(mode, lengths=(math.pi,) * 3)
                self.solve(mode, dt=0.025)

    def test_final_error_is_not_maximum_over_time(self):
        for mode in ("seq", "omp"):
            with self.subTest(mode=mode):
                report, _ = self.solve(mode, steps=14, dt=0.06)
                self.assertGreater(report["error_max_time"], 2 * report["error_final"])

    def test_fixed_time_second_order(self):
        for mode in ("seq", "omp"):
            errors = []
            for n, steps in ((9, 8), (17, 16), (33, 32)):
                with self.subTest(mode=mode, n=n):
                    report, _ = self.solve(mode, n=n, steps=steps, dt=0.25 / steps)
                    errors.append(report["error_final"])
            for coarse, fine in zip(errors, errors[1:]):
                self.assertGreater(coarse / fine, 3.7)
                self.assertLess(coarse / fine, 4.3)

    def test_openmp_threads_and_serial_agreement(self):
        for steps in (0, 1, 2, 20):
            _, serial = self.solve("seq", steps=steps)
            for threads in (1, 2, 4):
                with self.subTest(threads=threads, steps=steps):
                    _, parallel = self.solve("omp", steps=steps, threads=threads)
                    for actual, reference in zip(parallel, serial):
                        self.assertAlmostEqual(actual, reference, delta=3e-12)

    def test_numerical_conditions_and_help(self):
        cases = [
            ["--n", "2"],
            ["--steps", "-1"],
            ["--dt", "100"],
            ["--dt", "-0.1"],
            ["--lx", "0"],
            ["--ly", "-1"],
            ["--lz", "inf"],
            ["--n", "3", "--lx", "2", "--ly", "2", "--lz", "2", "--dt", "1"],
        ]
        for mode in ("seq", "omp"):
            help_result = self.invoke(mode, ["--help"])
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
            self.assertTrue(help_result.stdout.strip())
            for args in cases:
                with self.subTest(mode=mode, args=args):
                    result = self.invoke(mode, args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertTrue((result.stderr + result.stdout).strip())


if __name__ == "__main__":
    unittest.main()
