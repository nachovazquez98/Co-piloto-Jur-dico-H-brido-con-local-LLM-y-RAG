"""Analiza los ejemplos de la app en modo público y los copia a data/demo/ (consume cuota).

La configuración es la de app/arranque.py: conceptos y síntesis con Gemma 4 en Cloudflare Workers AI, búsqueda
semántica exacta y fichas precalculadas. Cada ejemplo se analiza con `demo --ejemplos` (caché de resultados, ~650
neuronas los 20) y de cada uno se copia a data/demo/ el resultado más reciente hecho con ese modelo y sin delito
elegido, con un índice (ejemplos.json); la app los muestra sin llamar al modelo. Con las credenciales de Workers AI en
el entorno (COPILOTO_LLM_BASE_URL y COPILOTO_LLM_API_KEY), desde la raíz:

    python app/exportar_demo.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
os.environ.setdefault("COPILOTO_MODO_PUBLICO", "true")
os.environ.setdefault("COPILOTO_CACHE_RESULTADOS", "true")  # antes de arranque, que la apaga en modo público
importlib.import_module("arranque")
from copiloto_juridico import config  # noqa: E402
from copiloto_juridico.cache_resultados import CACHE_DIR, normalizar  # noqa: E402
from copiloto_juridico.cli import cmd_demo  # noqa: E402
from copiloto_juridico.ejemplos import EJEMPLOS  # noqa: E402

DESTINO = RAIZ / "data" / "demo"


def main() -> None:
    cmd_demo(argparse.Namespace(ejemplos=True, max=None, rehacer=False))
    modelo = config.LLMSettings().model
    recientes: dict[str, tuple[dict, Path]] = {}
    for p in CACHE_DIR.glob("*.pkl"):
        try:
            with open(p, "rb") as f:
                guardado = pickle.load(f)  # archivos que escribe la propia app en este equipo
        except (OSError, pickle.UnpicklingError, AttributeError, EOFError, ImportError):
            continue
        r = guardado["resultado"]
        if r.modelo != modelo or r.familias_elegidas:
            continue
        k = normalizar(r.consulta)
        if k not in recientes or guardado["fecha"] > recientes[k][0]["fecha"]:
            recientes[k] = (guardado, p)

    DESTINO.mkdir(parents=True, exist_ok=True)
    for viejo in DESTINO.glob("*.pkl"):
        viejo.unlink()
    filas, faltan = [], []
    for i, e in enumerate(EJEMPLOS, 1):
        par = recientes.get(normalizar(e.texto))
        if par is None:
            faltan.append(e.etiqueta)
            continue
        guardado, origen = par
        archivo = f"{i:02d}.pkl"
        shutil.copyfile(origen, DESTINO / archivo)
        filas.append({"etiqueta": e.etiqueta, "perfil": e.perfil, "archivo": archivo, "fecha": guardado["fecha"],
                      "segundos": round(guardado["resultado"].segundos, 1)})
    (DESTINO / "ejemplos.json").write_text(json.dumps(filas, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(filas)} de {len(EJEMPLOS)} ejemplos copiados a {DESTINO}")
    if faltan:
        sys.exit("Ejemplos sin resultado: " + "; ".join(faltan))


if __name__ == "__main__":
    main()
