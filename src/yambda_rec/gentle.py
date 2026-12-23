"""Keep the laptop usable and cooler during long jobs. Import this before polars, numpy or torch."""
import ctypes
import os
import sys
import time

CPU_THREADS = "4"  # of 8
for name in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, CPU_THREADS)

if sys.platform == "win32":  # below-normal priority: everything else on the laptop goes first
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x00004000)


class Breaks:
    """Call rest() after every training step: the GPU works about `busy` of the time and idles the rest."""

    def __init__(self, busy: float = 0.7):
        self.busy, self.last = busy, time.perf_counter()

    def rest(self) -> None:
        worked = time.perf_counter() - self.last
        time.sleep(min(worked * (1 - self.busy) / self.busy, 1.0))
        self.last = time.perf_counter()
