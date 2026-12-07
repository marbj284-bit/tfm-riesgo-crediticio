"""Fase 5: genera las explicaciones de las cinco alternativas.

Requisitos (fichero .env en la raíz del repositorio, que no se sube a GitHub):
- GROQ_API_KEY: clave de Groq (gpt-oss-120b de OpenAI, gratis).
- GEMINI_API_KEY: clave de Google AI Studio (Gemini Flash gratis).

Uso (desde la raíz del repositorio):
    python -m src.generar_explicaciones              # las cinco alternativas
    python -m src.generar_explicaciones A2 A4        # solo algunas
Los servicios gratuitos tienen un límite de peticiones diarias: si se alcanza,
el script se detiene guardando lo hecho. Basta con volver a lanzarlo otro día
y continúa donde se quedó. A4 necesita A2 y A5 necesita A3.
Los resultados se guardan en reports/explicaciones/A?.jsonl.
"""
from __future__ import annotations

import sys

from src import explicaciones as E


def main(alternativas: list[str] | None = None):
    entradas, _ = E.preparar_entradas()
    for alt in alternativas or list(E.ALTERNATIVAS):
        print(f"\n=== {alt}: {E.ALTERNATIVAS[alt][0]} ===", flush=True)
        try:
            res = E.generar(alt, entradas)
        except RuntimeError as e:
            if isinstance(e, E.LimiteDiario):
                raise
            print(e, flush=True)
            continue
        except E.LimiteDiario as e:
            print(f"Límite del servicio gratuito alcanzado. Vuelve a lanzar el script más tarde.\n{e}", flush=True)
            res = E.leer(alt)
        if len(res):
            print(f"{len(res)}/100 explicaciones | tokens entrada {res.tokens_entrada.sum():,} | "
                  f"tokens salida {res.tokens_salida.sum():,} | tiempo medio {res.segundos.mean():.2f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
