"""Cuota de Workers AI que consume un análisis en vivo en modo público (consume cuota).

Analiza los 20 ejemplos de la app con la configuración del modo público (app/arranque.py) y lee `usage` (tokens y neuronas) del
último fragmento de cada respuesta en streaming. Imprime una línea JSON por ejemplo y el resumen: mediana y máximo
de neuronas por análisis y cuántos análisis caben en las 10,000 neuronas diarias del plan gratuito. Con las
credenciales de Workers AI en el entorno (COPILOTO_LLM_BASE_URL y COPILOTO_LLM_API_KEY):

    python app/medir_neuronas.py
"""

from __future__ import annotations

import importlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("COPILOTO_MODO_PUBLICO", "true")
importlib.import_module("arranque")  # configuración del modo público antes de copiloto_juridico
from copiloto_juridico import config, llm  # noqa: E402

USOS: list[dict | None] = []
NEURONAS_DIARIAS = 10_000


class _Respuesta:
    """Envuelve la respuesta de `requests` para leer el `usage` del streaming sin alterar lo que recibe el cliente."""

    def __init__(self, r):
        object.__setattr__(self, "r", r)

    def __getattr__(self, n):
        return getattr(self.r, n)

    def __setattr__(self, n, v):  # p. ej. r.encoding = "utf-8" del cliente: a la respuesta real
        setattr(self.r, n, v)

    def __enter__(self):
        self.r.__enter__()
        return self

    def __exit__(self, *a):
        return self.r.__exit__(*a)

    def iter_lines(self, decode_unicode=True):
        uso = None
        try:
            for linea in self.r.iter_lines(decode_unicode=decode_unicode):
                if linea and linea.startswith("data:") and '"usage"' in linea:
                    try:
                        uso = json.loads(linea[5:]).get("usage") or uso
                    except ValueError:
                        pass
                yield linea
        finally:  # el cliente deja de leer en [DONE]
            USOS.append(uso)


def main() -> None:
    from copiloto_juridico.clasificador import construir_clasificador
    from copiloto_juridico.ejemplos import EJEMPLOS
    from copiloto_juridico.pipeline import Copiloto
    from copiloto_juridico.vectorstore import SentenciasStore

    post = llm.requests.post
    llm.requests.post = lambda *a, **k: _Respuesta(post(*a, **k))
    store = SentenciasStore(log=lambda _m: None)
    clas = construir_clasificador(store.corpus["tipo"].unique().tolist())
    cliente = llm.get_client(config.LLMSettings())
    filas = []
    for e in EJEMPLOS:
        USOS.clear()
        t, errores = time.time(), []
        for ev in Copiloto(store, clas, cliente).analizar(e.texto):
            if ev.tipo == "error":
                errores.append(ev.mensaje)
        u = [x for x in USOS if x]
        filas.append({"ejemplo": e.etiqueta, "perfil": e.perfil, "llamadas": len(USOS),
                      "segundos": round(time.time() - t, 1), "entrada": sum(x["prompt_tokens"] for x in u),
                      "salida": sum(x["completion_tokens"] for x in u),
                      "neuronas": round(sum(x.get("neurons", 0) for x in u), 2), "errores": errores})
        print(json.dumps(filas[-1], ensure_ascii=False), flush=True)
    n, seg = [f["neuronas"] for f in filas], [f["segundos"] for f in filas]
    print(json.dumps({"consultas": len(n), "mediana": statistics.median(n), "máximo": max(n),
                      "total": round(sum(n), 1), "segundos (mediana, máximo)": [statistics.median(seg), max(seg)],
                      "consultas por día con 10,000 neuronas (mediana)": int(NEURONAS_DIARIAS // statistics.median(n)),
                      "(máximo)": int(NEURONAS_DIARIAS // max(n))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
