#!/usr/bin/env bash
set -euo pipefail
interpreter=${1:-python3}
if ! "$interpreter" -c 'import sys
if sys.version_info < (3, 6):
    sys.exit("Unsupported integration-test interpreter: Python >=3.6 required; found " + sys.version.split()[0])
import typing, unittest
print("Integration-test interpreter: " + sys.executable + " (" + sys.version.split()[0] + ")")'; then
    printf '%s\n' 'Integration tests require a working Python >=3.6 executable with stdlib typing/unittest. Set PYTHON (local make) or WAVE_QA_PYTHON (submission) to its path. No tests or builds started by this target.' >&2
    exit 2
fi
