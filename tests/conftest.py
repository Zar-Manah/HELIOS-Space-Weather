"""Test-process environment: one OpenMP thread.

LightGBM and torch ship their own OpenMP runtimes on macOS.  When both are
loaded in one process, libomp's thread pool can segfault while a joblib
checkpoint is being unpickled (``__kmp_suspend_initialize_thread``).  The
cockpit already pins torch to one thread for the same reason (see
``helios_local.layer1_live``); the tests do the same for the whole process,
before any model library is imported, so the crash cannot take the runner down
and be mistaken for a data failure.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
