"""Facts about the machine or container a render run executes on."""

import os
from pathlib import Path

_CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("/proc/cpuinfo names no CPU model")


def container_vcpus() -> float:
    """The CPUs this container may use: its cgroup v2 quota, or every host CPU when it has none."""
    quota = _CGROUP_CPU_MAX.read_text().split() if _CGROUP_CPU_MAX.exists() else ["max"]
    if quota[0] == "max":
        return float(os.cpu_count())
    return int(quota[0]) / int(quota[1])
