"""Check the explicit host integration. Optional --apply for a clean checkout with the suite copied in."""

import argparse
import ast
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARK = "# >>> SURE_HNP_SUITE >>>"
ANCHOR = "        if m in (Classify, Conv, ConvTranspose, GhostConv,"
IMPORT = f"""{MARK}
from SURE_HNP_Suite.modules.sure_core import SureHNP, SureTap, sure_loss_wrapper
# <<< SURE_HNP_SUITE <<<

"""
BRANCH = """        if m in (SureTap, SureHNP):
            if i != 6 or f != -1 or n != 1 or ch[f] != 128 or args[0] != ch[f]:
                raise ValueError("SURE requires a single 128-channel post-P3 R18 tap at layer 6")
            c2 = ch[f]
        elif m in (Classify, Conv, ConvTranspose, GhostConv,"""


def patch(s):
    tree = ast.parse(s)
    (cl,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RTDETRDetectionModel")
    (loss,) = (n for n in cl.body if isinstance(n, ast.FunctionDef) and n.name == "loss")
    if [a.arg for a in loss.args.args] != ["self", "batch", "preds"]:
        raise ValueError("Unexpected loss signature")
    decorators = [ast.unparse(d) for d in loss.decorator_list]
    if MARK in s:
        if (
            s.count(IMPORT) != 1
            or s.count(BRANCH) != 1
            or decorators not in (["sure_loss_wrapper"], ["sure_loss_wrapper", "cdg_loss_wrapper"])
        ):
            raise ValueError("Incomplete or incompatible SURE integration")
        return s
    if decorators not in ([], ["cdg_loss_wrapper"]) or s.count(ANCHOR) != 1 or "sure_loss_wrapper" in s:
        raise ValueError("Unexpected parser or loss wrapper. Check manually.")
    lines = s.splitlines(keepends=True)
    start = (loss.decorator_list or [loss])[0].lineno - 1
    lines.insert(start, "    @sure_loss_wrapper\n")
    lines.insert(cl.lineno - 1, IMPORT)
    new = "".join(lines).replace(ANCHOR, BRANCH, 1)
    compile(new, "tasks.py", "exec")
    return new


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    root = a.repo.resolve()
    if not (root / "SURE_HNP_Suite/modules/sure_core.py").is_file():
        raise SystemExit("Copy the suite inside the target checkout before integration.")
    tasks = root / "ultralytics/nn/tasks.py"
    original = tasks.read_text(encoding="utf-8")
    new = patch(original)
    if new != original:
        if not a.apply:
            raise SystemExit("Dry run: host patch needed. Inspect the source, then use --apply.")
        backup = tasks.with_suffix(".py.sure_backup")
        if backup.exists():
            raise FileExistsError(backup)
        shutil.copy2(tasks, backup)
        tasks.write_text(new, encoding="utf-8")
    print("SURE parser and opt-in loss present. Single source: SURE_HNP_Suite/modules/sure_core.py")


if __name__ == "__main__":
    main()
