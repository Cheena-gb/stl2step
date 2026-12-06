"""STEP exchange in millimetres. Verify the staged file before replacing a target."""
from pathlib import Path
from tempfile import TemporaryDirectory

from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer


def read_step(path: Path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("STEPファイルを読み込めません。")
    shape = reader.OneShape()
    if shape.IsNull() or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("無効なB-repです。")
    return shape


def write_step(shape, target: Path, *, verify=None):
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "part.step"
        writer = STEPControl_Writer()
        if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone:
            raise ValueError("形状をSTEPに変換できません。")
        if writer.Write(str(staged)) != IFSelect_RetDone:
            raise OSError("STEPを書き込めません。")
        verified = read_step(staged)
        if verify is not None:
            verify(verified)
        staged.replace(target)
        return verified
