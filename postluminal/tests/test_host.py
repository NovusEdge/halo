import pytest

from postluminal import host


@pytest.mark.parametrize("cpu_max, expected", [("400000 100000\n", 4.0), ("150000 100000\n", 1.5)])
def test_container_vcpus_reads_the_cgroup_quota(tmp_path, monkeypatch, cpu_max, expected):
    path = tmp_path / "cpu.max"
    path.write_text(cpu_max)
    monkeypatch.setattr(host, "_CGROUP_CPU_MAX", path)
    assert host.container_vcpus() == expected


def test_container_without_a_quota_gets_every_cpu(tmp_path, monkeypatch):
    path = tmp_path / "cpu.max"
    path.write_text("max 100000\n")
    monkeypatch.setattr(host, "_CGROUP_CPU_MAX", path)
    monkeypatch.setattr(host.os, "cpu_count", lambda: 8)
    assert host.container_vcpus() == 8.0
