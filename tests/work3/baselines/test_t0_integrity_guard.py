"""T0 受保护文件、冻结 C43 权重与历史归档指纹防篡改门禁测试。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from apal.baselines_work3.integrity_guard import IntegrityGuard, sha256_file
from apal.baselines_work3.protocol import load_baselines_config, resolve_repo_path


def test_t0_protected_hashes_and_manifest_roundtrip(tmp_path: Path) -> None:
    """确认 actor_critic.py 与冻结 C43 哈希完全匹配且清单往返校验通过。"""
    cfg = load_baselines_config("suites").protected_assets
    actor_path = resolve_repo_path(cfg.actor_critic_relpath)
    c43_path = resolve_repo_path(cfg.c43_checkpoint_relpath)

    assert sha256_file(actor_path) == str(cfg.actor_critic_sha256)
    assert sha256_file(c43_path) == str(cfg.c43_checkpoint_sha256)

    guard = IntegrityGuard()
    manifest_file = guard.write_manifest(tmp_path / "protected_manifest.json")
    report = guard.verify(manifest_file)
    assert report["manifest_exists"] is True
    assert report["unchanged"] is True
    assert report["historical_file_count"] > 0

    # 在临时副本内模拟篡改 runs 清单条目，验证 verify() 必然精准捕获告警
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    first_key = next(iter(data["runs_historical_files"]))
    data["runs_historical_files"][first_key][1] = "0" * 64
    tampered_file = tmp_path / "tampered_manifest.json"
    tampered_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(AssertionError, match="篡改"):
        guard.verify(tampered_file)
