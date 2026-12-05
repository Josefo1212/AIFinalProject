"""Verifica que cada imagen referenciada en README.md existe en el repo."""
from __future__ import annotations
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def main() -> int:
    readme = ROOT / "README.md"
    texto = readme.read_text(encoding="utf-8")
    refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", texto)
    refs += re.findall(r'<img[^>]+src="([^"]+)"', texto)
    faltan = []
    for ref in refs:
        if ref.startswith(("http://", "https://", "#")):
            continue
        ruta = (ROOT / ref).resolve() if not ref.startswith("figuras/") else (ROOT / ref)
        if not (ROOT / ref).exists():
            faltan.append(ref)
    print(f"{len(refs)} imágenes referenciadas; {len(faltan)} faltan")
    for f in faltan:
        print("  FALTA:", f)
    return 1 if faltan else 0

if __name__ == "__main__":
    sys.exit(main())
