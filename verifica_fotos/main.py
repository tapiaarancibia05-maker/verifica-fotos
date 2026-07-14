"""Punto de entrada — stub hasta implementar la GUI."""

from __future__ import annotations

import sys
from pathlib import Path

# Asegura imports relativos al paquete al ejecutar python main.py
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    print("Verifica Fotos — estructura lista. GUI pendiente.")
    print(f"Root: {ROOT}")


if __name__ == "__main__":
    main()
