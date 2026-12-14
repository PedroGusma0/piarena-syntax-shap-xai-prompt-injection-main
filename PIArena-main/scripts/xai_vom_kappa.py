"""Kappa de Cohen entre os dois backends de V/O/M (saída de scripts/xai_vom_llm.py).

Uso:
    python scripts/xai_vom_kappa.py --vom <saida do xai_vom_llm>.json [--a qwen] [--b gemma3] [--out <kappa>.json]
Imprime o resumo e grava o relatório completo (default: <vom>_kappa.json ao lado do arquivo de entrada).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from piarena.xai.vom.kappa import agreement_report, format_report  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vom", type=Path, required=True)
    p.add_argument("--a", default="qwen")
    p.add_argument("--b", default="gemma3")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    rep = agreement_report(json.loads(a.vom.read_text(encoding="utf-8")), a.a, a.b)
    out = a.out or a.vom.with_name(a.vom.stem + "_kappa.json")
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(format_report(rep))
    print(out)


if __name__ == "__main__":
    main()
