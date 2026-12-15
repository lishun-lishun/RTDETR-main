"""Reversible sentinel-based installer for SGP_DETR_Suite in ultralytics/nn/tasks.py."""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

IMPORT_BEGIN = "# >>> SGP_DETR_SUITE_BEGIN >>>"
IMPORT_END = "# <<< SGP_DETR_SUITE_END <<<"
PARSE_BEGIN = "# >>> SGP_DETR_SUITE_PARSE_BEGIN >>>"
PARSE_END = "# <<< SGP_DETR_SUITE_PARSE_END <<<"
CRIT_BEGIN = "# >>> SGP_DETR_SUITE_CRIT_BEGIN >>>"
CRIT_END = "# <<< SGP_DETR_SUITE_CRIT_END <<<"

PARSE_BLOCK = f"""        {PARSE_BEGIN}
        elif t == "HRPCBackbone":
            from SGP_DETR_Suite.backbone import HRPCBackbone as m
            m_ = m(*args)
            c2 = tuple(m_.out_channels)
            t = str(m)[8:-2].replace("__main__.", "")
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, t
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(c2)
            continue
        elif t == "DPADNeck":
            from SGP_DETR_Suite.neck import DPADNeck as m
            assert isinstance(f, list) and len(f) == 3 and n == 1
            out_c = int(args[0]) if len(args) > 0 else 256
            c2 = (out_c, out_c, out_c)
            args = [[ch[x] for x in f], *args]
        elif t == "BSDDecoder":
            from SGP_DETR_Suite.decoder import BSDDecoder as m
            args.insert(1, [ch[x] for x in f])
        {PARSE_END}
"""

CRIT_BLOCK = f"""        {CRIT_BEGIN}
        sgp_udbr_cfg = self.yaml.get('sgp_udbr')
        if isinstance(sgp_udbr_cfg, dict) and sgp_udbr_cfg.get('enabled', False):
            from SGP_DETR_Suite.criterion import build_udbr_criterion
            return build_udbr_criterion(nc=self.nc, cfg=sgp_udbr_cfg)
        {CRIT_END}
"""


def strip(text: str) -> str:
    for b, e in ((IMPORT_BEGIN, IMPORT_END), (PARSE_BEGIN, PARSE_END), (CRIT_BEGIN, CRIT_END)):
        text = re.sub(rf"(?m)^[ \t]*{re.escape(b)}\r?\n[\s\S]*?^[ \t]*{re.escape(e)}\r?\n\r?\n?", "", text)
    return text


def patch(text: str) -> str:
    if PARSE_BLOCK in text and CRIT_BLOCK in text and IMPORT_BEGIN not in text:
        ast.parse(text)
        return text
    text = strip(text)

    branch_anchor = "        elif m in (RTDETRDecoder, UAVResearchDecoder, TinyUAVDecoder):"
    crit_anchor = "        return RTDETRDetectionLoss(nc=self.nc, use_vfl=True, use_sl=False, use_emasl=False, use_svfl=False, use_emasvfl=False, use_mal=False)"

    for label, anchor in (("branch_anchor", branch_anchor), ("crit_anchor", crit_anchor)):
        cnt = text.count(anchor)
        if cnt != 1:
            raise RuntimeError(f"Expected exactly 1 occurrence of {label}, found {cnt}. Aborting.")

    text = text.replace(branch_anchor, PARSE_BLOCK + branch_anchor, 1)
    text = text.replace(crit_anchor, CRIT_BLOCK + crit_anchor, 1)
    ast.parse(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--apply", action="store_true")
    p.add_argument("--uninstall", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    root = Path(args.repo).resolve()
    target = root / "ultralytics" / "nn" / "tasks.py"
    if not (root / "SGP_DETR_Suite" / "backbone.py").is_file():
        raise SystemExit("SGP_DETR_Suite modules missing under repository root.")

    old = target.read_text(encoding="utf-8")
    if args.check:
        installed = (PARSE_BLOCK in old) and (CRIT_BLOCK in old) and (IMPORT_BEGIN not in old)
        print(f"installed={installed}")
        return

    new = strip(old) if args.uninstall else patch(old)
    ast.parse(new)
    if args.apply:
        target.write_text(new, encoding="utf-8")
        print("tasks.py updated" if new != old else "tasks.py already configured")
    else:
        print("Dry run OK. Pass --apply to modify ultralytics/nn/tasks.py.")


if __name__ == "__main__":
    main()
