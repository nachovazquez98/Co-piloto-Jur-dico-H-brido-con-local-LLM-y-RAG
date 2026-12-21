"""Copia a data/demo/ los resultados de los ejemplos que la app completa dejó en su caché local.

En la rama main, `python -m copiloto_juridico.cli demo --ejemplos` analiza los ejemplos de los dos perfiles y los
guarda en data/cache/resultados/. Este script toma, de cada ejemplo, el resultado más reciente hecho con el modelo de
la app y sin delito elegido, y lo copia a data/demo/ con un índice (ejemplos.json). Uso, desde la raíz:

    python app/exportar_demo.py
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from copiloto_juridico import config  # noqa: E402
from copiloto_juridico.cache_resultados import CACHE_DIR, normalizar  # noqa: E402
from copiloto_juridico.ejemplos import EJEMPLOS  # noqa: E402

DESTINO = RAIZ / "data" / "demo"


def main() -> None:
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
        sys.exit("Sin resultado guardado (correr `demo --ejemplos` en la rama main): " + "; ".join(faltan))


if __name__ == "__main__":
    main()
