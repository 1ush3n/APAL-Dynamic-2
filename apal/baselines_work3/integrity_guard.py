"""工作三历史归档与受保护文件 SHA-256 指纹守卫（T0 零篡改门禁）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from apal.baselines_work3.protocol import get_repo_root, load_baselines_config, resolve_repo_path


def sha256_file(path: Path) -> str:
    """计算指定文件的 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class IntegrityGuard:
    """动态锁定受保护源码、权重、工艺 CSV 与历史 runs/ 归档目录，防止意外改写。"""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = repo_root if repo_root is not None else get_repo_root()
        self.cfg = load_baselines_config("suites")

    def default_manifest_path(self) -> Path:
        return (
            resolve_repo_path(self.cfg.output_root_relpath)
            / "stage0_audit"
            / "protected_fingerprints.json"
        )

    def collect_current_manifest(self) -> dict[str, Any]:
        """收集受保护核心资产与 runs/ 下除 work3_baselines 外的全量历史文件指纹。"""
        actor_path = resolve_repo_path(self.cfg.protected_assets.actor_critic_relpath)
        c43_path = resolve_repo_path(self.cfg.protected_assets.c43_checkpoint_relpath)
        assert actor_path.is_file(), f"缺少受保护文件: {actor_path}"
        assert c43_path.is_file(), f"缺少冻结 C43 权重: {c43_path}"

        actor_sha = sha256_file(actor_path)
        c43_sha = sha256_file(c43_path)
        assert actor_sha == str(self.cfg.protected_assets.actor_critic_sha256), (
            f"actor_critic.py 哈希校验失败: {actor_sha}"
        )
        assert c43_sha == str(self.cfg.protected_assets.c43_checkpoint_sha256), (
            f"冻结 C43 哈希校验失败: {c43_sha}"
        )

        data_files: dict[str, str] = {}
        data_dir = self.repo_root / "data"
        if data_dir.is_dir():
            for p in sorted(data_dir.rglob("*")):
                if p.is_file():
                    data_files[p.relative_to(self.repo_root).as_posix()] = sha256_file(p)

        runs_files: dict[str, list[Any]] = {}
        runs_dir = self.repo_root / "runs"
        if runs_dir.is_dir():
            for p in sorted(runs_dir.rglob("*")):
                rel = p.relative_to(self.repo_root).as_posix()
                # 排除本轮新建外部基线产物目录 runs/work3_baselines
                if rel == "runs/work3_baselines" or rel.startswith("runs/work3_baselines/"):
                    continue
                if p.is_file():
                    st = p.stat()
                    runs_files[rel] = [int(st.st_size), sha256_file(p)]

        return {
            "protected_assets": {
                "actor_critic_relpath": str(self.cfg.protected_assets.actor_critic_relpath),
                "actor_critic_sha256": actor_sha,
                "c43_checkpoint_relpath": str(self.cfg.protected_assets.c43_checkpoint_relpath),
                "c43_checkpoint_sha256": c43_sha,
            },
            "data_files": data_files,
            "runs_historical_file_count": len(runs_files),
            "runs_historical_files": runs_files,
        }

    def write_manifest(self, dest: Path | None = None) -> Path:
        """首次落盘受保护指纹清单。"""
        target = dest if dest is not None else self.default_manifest_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest = self.collect_current_manifest()
        target.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    def verify(self, manifest_path: Path | None = None) -> dict[str, Any]:
        """校验受保护核心资产与历史目录文件集合/字节哈希与基准清单完全一致。"""
        target = manifest_path if manifest_path is not None else self.default_manifest_path()
        current = self.collect_current_manifest()
        if not target.is_file():
            # 若尚未初始化清单，仍先完成核心硬编码哈希校验
            return {
                "manifest_exists": False,
                "actor_critic_sha256": current["protected_assets"]["actor_critic_sha256"],
                "c43_checkpoint_sha256": current["protected_assets"]["c43_checkpoint_sha256"],
                "historical_file_count": current["runs_historical_file_count"],
                "unchanged": True,
            }

        expected = json.loads(target.read_text(encoding="utf-8"))
        assert current["protected_assets"] == expected["protected_assets"], (
            "受保护核心文件哈希发生变化！"
        )
        assert current["data_files"] == expected["data_files"], "data/ 工艺数据文件发生变化！"

        cur_runs = current["runs_historical_files"]
        exp_runs = expected["runs_historical_files"]
        if set(cur_runs.keys()) != set(exp_runs.keys()):
            added = sorted(set(cur_runs.keys()) - set(exp_runs.keys()))[:5]
            removed = sorted(set(exp_runs.keys()) - set(cur_runs.keys()))[:5]
            raise AssertionError(
                f"runs/ 历史归档文件集合发生变化: added={added}, removed={removed}"
            )
        for rel, exp_val in exp_runs.items():
            if cur_runs[rel] != exp_val:
                raise AssertionError(
                    f"runs/ 历史文件发生篡改: {rel}, expected={exp_val}, current={cur_runs[rel]}"
                )

        return {
            "manifest_exists": True,
            "actor_critic_sha256": current["protected_assets"]["actor_critic_sha256"],
            "c43_checkpoint_sha256": current["protected_assets"]["c43_checkpoint_sha256"],
            "historical_file_count": len(cur_runs),
            "data_file_count": len(current["data_files"]),
            "unchanged": True,
        }
