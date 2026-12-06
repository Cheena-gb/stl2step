"""Headless planar B-rep conversion: python -m stl2step.convert INPUT OUTPUT --unit mm."""
import argparse
from pathlib import Path

from .faceted import export_faceted
from .mesh import read_surface


def main():
    parser = argparse.ArgumentParser(description="STLの面からSTEPソリッドを作成")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--unit", choices=("mm", "inch"), required=True)
    parser.add_argument("--repair-small", action="store_true", help="0.5 mm以内の局所修復を許可")
    args = parser.parse_args()
    if args.target.suffix.lower() not in {".stp", ".step"}:
        parser.error("出力には.stepまたは.stpを指定してください。")
    if args.target.exists():
        parser.error("出力先が既に存在します。別のファイル名を指定してください。")
    try:
        surface = read_surface(args.source, args.unit)
        (volume, bounds, faces), note = export_faceted(surface, args.target, args.repair_small)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    dims = " × ".join(f"{x:.4f}" for x in bounds[1] - bounds[0])
    print(f"{args.target}：{faces}面、{dims} mm、{volume:.4f} mm³。{note}")


if __name__ == "__main__":
    main()
