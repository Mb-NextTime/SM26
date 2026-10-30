"""Compiled seq/OpenMP checks using a closed-form discrete eigenmode, not a stencil."""

import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from typing import Sequence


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


def shape(x: float, y: float, z: float, lengths: Sequence[float]) -> float:
    return (
        math.sin(math.pi * x / lengths[0])
        * math.sin(math.pi * y / lengths[1])
        * math.sin(math.pi * z / lengths[2])
    )


def expected_errors(
    n: int, lengths: Sequence[float], dt: float, steps: int
) -> Sequence[float]:
    omega = math.pi * math.sqrt(sum(1.0 / length**2 for length in lengths))
    peak = max(math.sin(math.pi * i / (n - 1)) for i in range(n)) ** 3
    return [
        peak * abs(amplitude(n, lengths, dt, step) - math.cos(omega * dt * step))
        for step in range(steps + 1)
    ]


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

    def solve(
        self, mode, n=10, steps=20, lengths=LENGTHS, dt=None, threads=1, trace=None
    ):
        with tempfile.TemporaryDirectory(prefix="wave-test-") as directory:
            dump = Path(directory) / "field.json"
            args = ["--n", str(n), "--steps", str(steps), "--dump", str(dump)]
            for option, length in zip(("--lx", "--ly", "--lz"), lengths):
                args.extend((option, str(length)))
            if dt is not None:
                args.extend(("--dt", str(dt)))
            result = self.invoke(mode, args, threads)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            lines = result.stdout.splitlines()
            self.assertEqual(len(lines), steps + 2, result.stdout)
            report = json.loads(lines[-1], parse_constant=reject_constant)
            step_values = []
            for step, line in enumerate(lines[:-1]):
                match = re.fullmatch(r"step=(\d+) t=(\S+) error=(\S+)", line)
                self.assertIsNotNone(match, line)
                self.assertEqual(int(match.group(1)), step)
                time, error = float(match.group(2)), float(match.group(3))
                self.assertTrue(math.isfinite(time), line)
                self.assertTrue(math.isfinite(error), line)
                self.assertGreaterEqual(time, 0.0, line)
                self.assertGreaterEqual(error, 0.0, line)
                step_values.append((time, error))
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
        errors = expected_errors(n, lengths, expected_dt, steps)
        for step, ((time, error), expected) in enumerate(zip(step_values, errors)):
            self.assertEqual(time, step * report["dt"])
            self.assertAlmostEqual(error, expected, delta=3e-11, msg=str(step))
        self.assertEqual(step_values[0], (0.0, 0.0))
        self.assertEqual(report["t_final"], step_values[-1][0])
        self.assertEqual(report["error_final"], step_values[-1][1])
        self.assertEqual(
            report["error_max_time"], max(error for _, error in step_values)
        )
        if trace is not None:
            trace.extend(step_values)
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
                        x, y, z = (
                            index * length / (n - 1)
                            for index, length in zip((i, j, k), lengths)
                        )
                        phi = shape(x, y, z, lengths)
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
            for length in (1.0, math.pi):
                for n in (3, 10):
                    for steps in (0, 1, 20):
                        with self.subTest(mode=mode, length=length, n=n, steps=steps):
                            self.solve(mode, n=n, steps=steps, lengths=(length,) * 3)
            with self.subTest(mode=mode, dt=0.025):
                self.solve(mode, dt=0.025)

    def test_c_shape_physical_coordinates(self):
        cases = []
        for lengths in (LENGTHS, (1.0,) * 3, (math.pi,) * 3):
            cases.append((tuple(length / 2 for length in lengths), lengths, 1.0))
            for fractions in ((0.17, 0.31, 0.73), (0.42, 0.67, 0.23)):
                point = tuple(
                    fraction * length for fraction, length in zip(fractions, lengths)
                )
                cases.append((point, lengths, shape(*point, lengths)))
            for axis in range(3):
                for boundary in (0.0, lengths[axis]):
                    point = [0.37 * length for length in lengths]
                    point[axis] = boundary
                    cases.append((point, lengths, 0.0))
        source = """#include "common.h"
int main(void) {
    double x, y, z, lx, ly, lz;
    while (scanf("%lf %lf %lf %lf %lf %lf", &x, &y, &z, &lx, &ly, &lz) == 6)
        printf("%.17g\\n", shape(x, y, z, lx, ly, lz));
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="wave-shape-test-") as directory:
            executable = str(Path(directory) / "shape")
            command = shlex.split(os.environ.get("CC", "gcc"))
            command += shlex.split(os.environ.get("CPPFLAGS", ""))
            command += shlex.split(os.environ.get("CFLAGS", "-O3 -std=c99"))
            command += ["-I", str(ROOT / "src"), "-x", "c", "-", "-o", executable]
            command += shlex.split(os.environ.get("LDFLAGS", ""))
            command += ["-lm"] + (["-lrt"] if sys.platform.startswith("linux") else [])
            compiled = subprocess.run(
                command,
                input=source,
                universal_newlines=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            data = "".join(
                " ".join(str(value) for value in (*point, *lengths)) + "\n"
                for point, lengths, _ in cases
            )
            result = subprocess.run(
                [executable],
                input=data,
                universal_newlines=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
        values = result.stdout.splitlines()
        self.assertEqual(len(values), len(cases))
        for actual, (point, lengths, expected) in zip(values, cases):
            with self.subTest(point=point, lengths=lengths):
                self.assertAlmostEqual(float(actual), expected, delta=2e-14)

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
            serial_trace = []
            _, serial = self.solve("seq", steps=steps, trace=serial_trace)
            for threads in (1, 2, 4):
                with self.subTest(threads=threads, steps=steps):
                    parallel_trace = []
                    _, parallel = self.solve(
                        "omp", steps=steps, threads=threads, trace=parallel_trace
                    )
                    for (time, error), (reference_time, reference_error) in zip(
                        parallel_trace, serial_trace
                    ):
                        self.assertEqual(time, reference_time)
                        self.assertAlmostEqual(error, reference_error, delta=3e-12)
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
