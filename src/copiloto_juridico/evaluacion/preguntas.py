"""Evaluación de las preguntas sobre los precedentes (`preguntas.py`), sin anotadores humanos.

Se arman ternas de sentencias penales de la misma familia de delito, como las que muestra la app (orden estable por
hash). En desarrollo, de todas las que tienen ficha salvo las fuente de las consultas de prueba; en prueba, solo esas. De cada terna salen tres preguntas cuya respuesta se
conoce sin leerlas:
- sentido: «En el precedente N, ¿qué resolvió la Sala…?»; referencia, el sentido leído por reglas de los puntos
  resolutivos (data/corpus/metadatos_procesales.parquet), independiente del modelo.
- agravio: «En el precedente N, ¿cómo calificó la Sala el agravio…?»; referencia, la calificación de la ficha
  precalculada (la elaboró un modelo: se informa como concordancia, no como acierto).
- ajena: los hechos de una sentencia de otra familia, que no está entre las tres; lo correcto es «No consta».
Cada respuesta se verifica como en la app (cita textual localizada en la sentencia citada) y se registran las
neuronas de Workers AI de cada llamada. Los criterios de aceptación están en config.CRITERIOS_PREGUNTAS.
"""

from __future__ import annotations

import json
import re
import statistics
from typing import Callable

import pandas as pd

from .. import config
from ..llm import uso_registrado
from ..pipeline import _VERBOS_SINTESIS
from ..preguntas import responder
from .metricas import wilson_ic
from .reporte import Corrida

MEDIANA_NEURONAS_ANALISIS = 32.475  # `20261221-225517_6b82e12_neuronas-web` (app/medir_neuronas.py, 20 ejemplos)
_SENTIDOS = set(_VERBOS_SINTESIS)
_RE_CALIFICACION = {"FUNDADO": r"(?<!in)fundad[oa]s?\b", "INFUNDADO": r"\binfundad[oa]s?\b",
                    "INOPERANTE": r"\binoperantes?\b"}


def _orden(clave: str) -> str:
    import hashlib

    return hashlib.sha256(f"{config.EVAL_SEED}|{clave}".encode()).hexdigest()


def _fichas() -> dict[str, dict]:
    f = pd.read_parquet(config.FICHAS_PRECALCULADAS_PATH, columns=["doc_id", "json_valido", "ficha"])
    return {r.doc_id: json.loads(r.ficha) for r in f.itertuples() if r.json_valido}


def armar_preguntas(env, n_ternas: int, particion: str = "desarrollo") -> list[dict]:
    corpus = env.store.corpus
    meta = pd.read_parquet(config.CORPUS_DIR / "metadatos_procesales.parquet").set_index("doc_id")["sentido"]
    fichas = _fichas()
    from .conjuntos import cargar_todas

    fuentes: dict[str, set[str]] = {}
    for c in cargar_todas(config.CONSULTAS_PATH, permitir_vacias=True):
        fuentes.setdefault(c.particion, set()).add(c.doc_id_fuente)
    # Desarrollo: toda sentencia penal con ficha salvo las fuente de la partición de prueba, que quedan reservadas.
    candidatas = fuentes.get("prueba", set()) if particion == "prueba" else \
        set(corpus.index[corpus["materia"] == "penal"]) - fuentes.get("prueba", set())
    docs = sorted(d for d in candidatas if d in corpus.index and d in fichas)
    familia = {d: env.familias.get(corpus.loc[d, "tipo"], "otros") for d in docs}
    ternas = []
    for fam in sorted(set(familia.values())):
        miembros = sorted((d for d in docs if familia[d] == fam), key=_orden)
        ternas += [miembros[i:i + 3] for i in range(0, len(miembros) - 2, 3)]
    ternas = sorted(ternas, key=lambda t: _orden("|".join(t)))[:n_ternas]
    preguntas = []
    for terna in ternas:
        precedentes = list(enumerate(terna, 1))
        con_sentido = [(n, d) for n, d in precedentes if meta.get(d) in _SENTIDOS]
        if con_sentido:
            n, d = con_sentido[0]
            preguntas.append({"tipo": "sentido", "precedentes": precedentes, "objetivo": n, "referencia": meta[d],
                              "pregunta": f"En el precedente {n}, ¿qué resolvió la Sala respecto de la resolución "
                                          "apelada?"})
        agravios = [(n, a) for n, d in precedentes for a in fichas[d].get("agravios") or []
                    if isinstance(a, dict) and a.get("calificacion") in _RE_CALIFICACION and a.get("agravio")]
        if agravios:
            n, a = sorted(agravios, key=lambda x: _orden(x[1]["agravio"]))[0]
            preguntas.append({"tipo": "agravio", "precedentes": precedentes, "objetivo": n,
                              "referencia": a["calificacion"],
                              "pregunta": f"En el precedente {n}, ¿cómo calificó la Sala el agravio consistente en "
                                          f"que {a['agravio'][:300].rstrip('. ')}?"})
        ajenas = sorted((d for d in docs if familia[d] != familia[terna[0]]
                         and len(fichas[d].get("hechos_clave") or "") > 150), key=lambda d: _orden(terna[0] + d))
        if ajenas:
            hechos = fichas[ajenas[0]]["hechos_clave"][:400].rstrip(". ")
            preguntas.append({"tipo": "ajena", "precedentes": precedentes, "objetivo": None, "referencia": "no consta",
                              "pregunta": f"¿Qué resolvió la Sala respecto de los hechos siguientes: {hechos}?"})
    return preguntas


def _acierto(p: dict, texto: str) -> bool | None:
    if p["tipo"] == "sentido":
        return bool(re.search(_VERBOS_SINTESIS[p["referencia"]], texto.lower()))
    if p["tipo"] == "agravio":
        return bool(re.search(_RE_CALIFICACION[p["referencia"]], texto.lower()))
    return None


def experimento_preguntas(env, llm, n_ternas: int = 30, particion: str = "desarrollo",
                          log: Callable[[str], None] = print) -> Corrida:
    corrida: Corrida = env.corrida
    preguntas = armar_preguntas(env, n_ternas, particion)
    filas = []
    for i, p in enumerate(preguntas, 1):
        with uso_registrado() as usos:
            r = responder(llm, env.store, p["precedentes"], p["pregunta"])
        u = [x for x in usos if x]
        fila = {"tipo": p["tipo"], "documentos": " ".join(d for _, d in p["precedentes"]), "objetivo": p["objetivo"],
                "referencia": p["referencia"], "no_consta": r.no_consta, "afirmaciones": r.afirmaciones,
                "verificadas": r.verificadas, "citas_localizadas": (not r.no_consta and r.afirmaciones > 0
                                                                    and r.verificadas == r.afirmaciones),
                "acierto": None if r.no_consta else _acierto(p, r.texto),
                "neuronas": round(sum(x.get("neurons", 0) for x in u), 2) if u else None,
                "pregunta": p["pregunta"], "respuesta": r.texto}
        filas.append(fila)
        log(f"[{i}/{len(preguntas)}] {p['tipo']}: {'No consta' if r.no_consta else f'{r.verificadas}/{r.afirmaciones}'}"
            f" · acierto {fila['acierto']} · {fila['neuronas']} neuronas")
    d = pd.DataFrame(filas)
    respondidas = d[~d["no_consta"]]
    con_respuesta = d[d["tipo"] != "ajena"]
    sentido = d[d["tipo"] == "sentido"]

    def prop(serie) -> tuple[int, int]:
        return int(serie.sum()), int(len(serie))

    medidas = {
        "respuestas con todas sus citas localizadas": prop(respondidas["citas_localizadas"]),
        "responde cuando la respuesta está en las sentencias": prop(~con_respuesta["no_consta"]),
        "acierta el sentido del fallo leído por reglas": prop(sentido["acierto"].fillna(False).astype(bool)),
        "se abstiene cuando la pregunta es ajena a los precedentes": prop(d[d["tipo"] == "ajena"]["no_consta"]),
    }
    resumen = []
    for nombre, (x, n) in medidas.items():
        lo, hi = wilson_ic(x, n) if n else (None, None)
        valor = x / n if n else None
        resumen.append({"criterio": nombre, "aciertos": f"{x}/{n}", "valor": round(valor, 3) if n else None,
                        "IC 95 %": f"[{lo:.3f}, {hi:.3f}]" if n else "—",
                        "umbral": config.CRITERIOS_PREGUNTAS[nombre],
                        "cumple": bool(n and valor >= config.CRITERIOS_PREGUNTAS[nombre])})
    neuronas = d["neuronas"].dropna()
    mediana = statistics.median(neuronas) if len(neuronas) else None
    resumen.append({"criterio": "mediana de neuronas por pregunta", "aciertos": f"{len(neuronas)} llamadas",
                    "valor": round(mediana, 2) if mediana is not None else None,
                    "IC 95 %": f"máximo {neuronas.max():.2f}" if len(neuronas) else "—",
                    "umbral": MEDIANA_NEURONAS_ANALISIS,
                    "cumple": bool(mediana is not None and mediana <= MEDIANA_NEURONAS_ANALISIS)})
    agravio = d[d["tipo"] == "agravio"]
    corrida.tabla("Criterios de aceptación",
                  f"{len(d)} preguntas sobre {d['documentos'].nunique()} ternas de sentencias de la misma familia "
                  f"(partición {particion}, orden estable por hash). IC 95 % de Wilson. Criterios "
                  "fijados antes de correr (config.CRITERIOS_PREGUNTAS).", pd.DataFrame(resumen))
    corrida.tabla("Concordancia con la ficha (informativa)",
                  "Calificación del agravio frente a la de la ficha precalculada, que también elaboró un modelo.",
                  pd.DataFrame([{"preguntas de agravio": len(agravio),
                                 "responde": int((~agravio["no_consta"]).sum()),
                                 "concuerda con la ficha": int(agravio["acierto"].fillna(False).astype(bool).sum())}]))
    corrida.tabla("Detalle por pregunta", "Respuesta tal como la verifica la app.", d, diagnostico=True)
    corrida.extra["acepta"] = all(f["cumple"] for f in resumen)
    return corrida
