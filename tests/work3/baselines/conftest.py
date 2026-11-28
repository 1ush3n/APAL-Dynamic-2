"""工作三对比实验完整单元测试公共夹具（pytest conftest）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from apal.baselines_work3.harness import Work3FairEvalHarness, build_work3_env, load_suite_specs
from apal.baselines_work3.method_comparisons.preference_heads import load_c43_frozen_actor
from apal.baselines_work3.protocol import (
    WORK3_OFFICIAL_WEIGHTS,
    configure_rtx4060_runtime,
    lock_all_seeds,
)
from apal.baselines_work3.visible_wrapper import VisibleOnlyEnvProxy


@pytest.fixture(scope="session", autouse=True)
def _runtime_guard() -> None:
    configure_rtx4060_runtime(vram_fraction=0.85)
    lock_all_seeds(43, deterministic_torch=True)


@pytest.fixture(scope="session")
def main_specs() -> dict[str, dict[str, Any]]:
    return load_suite_specs("main_industrial")


@pytest.fixture(scope="session")
def blind_specs() -> dict[str, dict[str, Any]]:
    return load_suite_specs("blind_extrapolation")


@pytest.fixture(scope="session")
def c43_actor_cpu() -> Any:
    return load_c43_frozen_actor(device="cpu")


@pytest.fixture()
def env_680_public(main_specs: dict[str, dict[str, Any]]) -> Any:
    return build_work3_env(main_specs["680/public_release"], weights=WORK3_OFFICIAL_WEIGHTS)


@pytest.fixture()
def env_283_public(main_specs: dict[str, dict[str, Any]]) -> Any:
    return build_work3_env(main_specs["283/public_release"], weights=WORK3_OFFICIAL_WEIGHTS)


@pytest.fixture()
def eval_harness(tmp_path: Path) -> Work3FairEvalHarness:
    return Work3FairEvalHarness(output_dir=tmp_path / "harness_out", suite_name="main_industrial")
