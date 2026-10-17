import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, Optional, Sequence
import unittest


ROOT = Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="wave workflow ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.root / "scripts").mkdir()
        (self.root / "src").mkdir()
        (self.root / "src" / "main.cpp").write_text("")
        shutil.copyfile(str(ROOT / "Makefile"), str(self.root / "Makefile"))
        for name in ("check-python.sh", "polus-job.sh", "submit-polus.sh"):
            shutil.copyfile(
                str(ROOT / "scripts" / name), str(self.root / "scripts" / name)
            )
        self.marker = self.root / "calls"
        self.environment = os.environ.copy()
        for name in (
            "LSB_JOBID",
            "MAKEFLAGS",
            "MFLAGS",
            "MAKELEVEL",
            "WAVE_QA_PYTHON",
            "BASH_ENV",
            "ENV",
        ):
            self.environment.pop(name, None)
        self.environment.update(
            PATH=str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
            WORKFLOW_CALLS=str(self.marker),
        )
        self.stub("compiler", 'printf "compiler\\n" >> "$WORKFLOW_CALLS"\nexit 97\n')
        self.old_python = self.stub(
            "old-python",
            "exec "
            + shlex.quote(sys.executable)
            + ' -c \'import sys; sys.version_info = (3, 4, 9); sys.version = "3.4.9"; exec(sys.argv[1])\' "$2"\n',
        )

    def stub(self, name: str, body: str) -> Path:
        path = self.bin / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o755)
        return path

    def run_command(
        self, command: Sequence[str], environment: Optional[Dict[str, str]] = None
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            command,
            cwd=str(self.root),
            env=self.environment if environment is None else environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=20,
        )

    def make_command(self, target: str, python: str) -> Sequence[str]:
        self.assertIsNotNone(MAKE, "workflow regressions require make")
        return [
            MAKE,
            "-j8",
            target,
            "PYTHON=" + python,
            "CXX=./bin/compiler",
            "CXX_OMP=./bin/compiler",
            "MPICXX=./bin/compiler",
        ]

    def assert_early_rejection(
        self, result: subprocess.CompletedProcess, diagnostic: str
    ) -> None:
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(diagnostic, result.stdout)
        self.assertFalse(self.marker.exists(), result.stdout)
        self.assertFalse((self.root / "build").exists(), result.stdout)

    def test_bad_python_precedes_parallel_test_builds(self) -> None:
        for python in (str(self.old_python), str(self.bin / "missing-python")):
            for target in ("test", "test-serial", "test-omp", "test-mpi", "test-all"):
                with self.subTest(python=python, target=target):
                    result = self.run_command(self.make_command(target, python))
                    self.assert_early_rejection(result, "Python >=3.6")

    def test_bad_job_python_precedes_module_clean_and_compilers(self) -> None:
        for name in ("module", "make", "g++", "mpicxx", "mpiexec"):
            self.stub(name, 'printf "unexpected\\n" >> "$WORKFLOW_CALLS"\nexit 97\n')
        environment = dict(self.environment, LSB_JOBID="stub-allocation")
        for python in (str(self.old_python), str(self.bin / "missing-python")):
            with self.subTest(python=python):
                result = self.run_command(
                    ["bash", "scripts/polus-job.sh", "qa", str(self.root), python],
                    environment,
                )
                self.assert_early_rejection(result, "Python >=3.6")

    def test_parallel_polus_targets_require_allocation_before_build(self) -> None:
        for target in ("smoke-polus", "qa-polus", "qa-polus-full"):
            with self.subTest(target=target):
                result = self.run_command(self.make_command(target, sys.executable))
                self.assert_early_rejection(result, "outside an LSF allocation")

    def test_submission_preserves_arguments_and_literal_resources(self) -> None:
        self.stub("bsub", 'printf "%s\\0" "$@" > "$WORKFLOW_CALLS"\n')
        python = str(self.root / "shared python" / "python3")
        environment = dict(self.environment, WAVE_QA_PYTHON=python)
        for mode in ("qa", "smoke"):
            with self.subTest(mode=mode):
                result = self.run_command(
                    ["bash", "scripts/submit-polus.sh", mode], environment
                )
                self.assertEqual(result.returncode, 0, result.stdout)
                arguments = self.marker.read_bytes().decode().split("\0")[:-1]
                self.assertEqual(
                    arguments[:10],
                    [
                        "-q",
                        "short",
                        "-J",
                        "wave-" + mode,
                        "-W",
                        "00:10",
                        "-n",
                        "6",
                        "-R",
                        "span[hosts=1] rusage[mem=1024]",
                    ],
                )
                self.assertEqual(arguments[10], "-oo")
                self.assertEqual(arguments[12], "-eo")
                for value, suffix in ((arguments[11], ".out"), (arguments[13], ".err")):
                    self.assertTrue(
                        value.startswith(str(self.root / "logs" / (mode + "-")))
                    )
                    self.assertTrue(value.endswith(".%J" + suffix))
                self.assertEqual(
                    arguments[14:],
                    [
                        "bash",
                        "-l",
                        str(self.root / "scripts" / "polus-job.sh"),
                        mode,
                        str(self.root),
                        python,
                    ],
                )
                self.assertTrue((self.root / "logs").is_dir())
                self.assertIn("slots=6", result.stdout)
                self.assertIn("resource=rusage[mem=1024]", result.stdout)
                self.assertNotIn("/slot", result.stdout)

    def test_smoke_job_does_not_require_python(self) -> None:
        python = self.stub(
            "forbidden-python", 'printf "python\\n" >> "$WORKFLOW_CALLS"\nexit 97\n'
        )
        for name in ("module", "g++", "mpicxx", "mpiexec", "date"):
            self.stub(name, "exit 0\n")
        self.stub("make", 'printf "%s\\n" "$@" >> "$WORKFLOW_CALLS"\n')
        self.stub("timeout", 'shift\nexec "$@"\n')
        result = self.run_command(
            ["bash", "scripts/polus-job.sh", "smoke", str(self.root), str(python)],
            dict(self.environment, LSB_JOBID="stub-allocation"),
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        calls = self.marker.read_text().splitlines()
        self.assertIn("clean", calls)
        self.assertIn("smoke-polus", calls)
        self.assertIn("PYTHON=" + str(python), calls)
        self.assertNotIn("python", calls)
