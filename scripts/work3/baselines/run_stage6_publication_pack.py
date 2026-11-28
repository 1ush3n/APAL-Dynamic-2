"""Stage 6 执行脚本：聚合全部阶段评测结果，生成三层统计 JSON、IEEE 五区块表与 300 DPI 双联图。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apal.baselines_work3.integrity_guard import IntegrityGuard
from apal.baselines_work3.stats_and_report import build_publication_pack


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="工作三 Stage 6 论文出版级统计与图表生成脚本")
    parser.add_argument(
        "--inputs-root",
        default="runs/work3_baselines",
        help="递归扫描该目录下全部评测 CSV",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/work3_baselines/stage6_publication_pack",
    )
    parser.add_argument("--reference-algo", default="Multi-Only A1")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args(argv)

    guard = IntegrityGuard()
    guard.verify()

    scan_root = ROOT / Path(args.inputs_root)
    csv_files = sorted(p for p in scan_root.rglob("*.csv") if "stage6_publication_pack" not in p.as_posix())
    assert csv_files, f"在 {scan_root} 下未找到任何评测 CSV，请先运行 Stage 0~5"

    res = build_publication_pack(
        csv_paths=csv_files,
        output_dir=ROOT / Path(args.output_dir),
        reference_algo=str(args.reference_algo),
        n_boot=int(args.n_boot),
    )
    guard.verify()
    print(json.dumps({"status": "OK", **res}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
