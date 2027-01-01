# SPDX-License-Identifier: Apache-2.0
"""Measure a fixed amount of parallel CPU work, not just one idle core."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
import subprocess
import time

CORES = os.cpu_count() or 1
BLOCK = bytes(range(256)) * 4096
JOBS = CORES * 24


def profile():
    model = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.model'], text=True,
                                    env=dict(os.environ, LC_ALL='C')).strip()
    return dict(model=model, workers=CORES, jobs=JOBS, bytes=len(BLOCK), algorithm='sha256')


def work(_):
    # hashlib runs outside Python's GIL. Many small jobs let fast cores take more.
    return hashlib.sha256(BLOCK).digest()


@contextmanager
def probe():
    with ThreadPoolExecutor(max_workers=CORES) as pool:
        def elapsed_ns():
            start = time.perf_counter_ns()
            list(pool.map(work, range(JOBS)))
            return time.perf_counter_ns() - start

        yield elapsed_ns
