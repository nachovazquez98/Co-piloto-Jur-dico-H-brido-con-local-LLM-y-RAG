"""Experimentos de evaluación (sección 6 del informe).

Diseño:
- Los experimentos de **recuperación y clasificación** no llaman al LLM: los conceptos clave de cada consulta se
  precalculan una vez (`conceptos`) y se leen de caché. Así son rápidos, baratos y reproducibles.
- Los de **QC, generación y latencia** sí usan el LLM. Las respuestas se guardan en una caché en disco
  (`evaluacion/cache/llm.jsonl`) para que una corrida interrumpida continúe donde quedó; latencia nunca usa
  caché porque mide tiempos reales.
- Toda función que calcula métricas recibe datos ya preparados, para poder probarla sin GPU ni Ollama.

Advertencia metodológica (*leave-one-out*): en el conjunto A la consulta se redactó a partir de una sentencia
que está en el corpus. Esa sentencia suele recuperarse y su tipo "vota" por sí mismo en el clasificador, lo que
infla la exactitud de clasificación respecto al uso real (donde el caso del usuario no está en el corpus). Por
eso la clasificación se reporta también *sin la fuente* (la sentencia fuente se excluye de la búsqueda que
alimenta el voto y del k-NN). La recuperación del documento fuente, en cambio, sí debe incluirla.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .. import config, prompts
from ..clasificador import COMPONENTES, PENALIZACIONES, PesosClasificador, puntuar
from . import metricas as m
from .conjuntos import Consulta
from .reporte import Corrida

# --------------------------------------------------------------------------------------------------------------
# Utilidades de métricas por consulta
# --------------------------------------------------------------------------------------------------------------


def familia_de_categoria(categoria: str, familias: dict[str, str]) -> str:
    """Familia de una categoría del clasificador: a nivel familia la clave ya la contiene."""
    if categoria.startswith("penal/familia/"):
        return categoria.split("/", 2)[2]
    return familias.get(categoria, categoria)


def resumen_categorias(verdad_tipo: str, verdad_familia: str, ranking: list[str],
                       tipos_de: Callable[[str], list[str]], familias: dict[str, str], k: int = 3) -> dict:
    """Aciertos de clasificación de una consulta.

    - hit3_tipo: el tipo correcto queda dentro del filtro (los tipos que cubren las k primeras categorías);
    - hit3_familia: alguna de las k primeras categorías es de la familia correcta;
    - top1_tipo / top1_familia: la primera categoría es la correcta (top1_tipo es NaN si la categoría agrupa
      varios tipos, como al clasificar por familia).
    """
    top_k = [t for c in ranking[:k] for t in tipos_de(c)]
    fams_k = {familia_de_categoria(c, familias) for c in ranking[:k]}
    primera = ranking[0] if ranking else ""
    tipos_primera = tipos_de(primera) if primera else []
    return {
        "hit3_tipo": float(verdad_tipo in top_k),
        "hit3_familia": float(verdad_familia in fams_k),
        "top1_tipo": float(tipos_primera == [verdad_tipo]) if len(tipos_primera) <= 1 else float("nan"),
        "top1_familia": float(familia_de_categoria(primera, familias) == verdad_familia) if primera else 0.0,
        "pred_tipo": primera, "pred_familia": familia_de_categoria(primera, familias) if primera else "",
    }


def metricas_documento(ids: list[str], fuente: str) -> dict:
    """Recuperación del documento conocido: Hit@1/3/5/10 y rango recíproco (lista de hasta 30)."""
    rels = [1 if d == fuente else 0 for d in ids]
    return {"hit1": m.hit_at_k(rels, 1), "hit3": m.hit_at_k(rels, 3), "hit5": m.hit_at_k(rels, 5),
            "hit10": m.hit_at_k(rels, 10), "rr": m.reciprocal_rank(rels), "rango": m.rango_primer_acierto(rels)}


def relevancias_metadatos(ids: list[str], tipo: str, familia: str, doc_tipo: dict[str, str],
                          familias: dict[str, str]) -> list[int]:
    """Relevancia aproximada por metadatos: 2 = mismo tipo, 1 = misma familia, 0 = otra cosa.

    Es una aproximación barata del juicio humano (no ve el contexto fáctico); sirve mientras no hay juicios y
    para comparar variantes, pero el número reportable de nDCG es el del conjunto B anotado."""
    out = []
    for d in ids:
        t = doc_tipo.get(d)
        out.append(2 if t == tipo else 1 if familias.get(t, t) == familia else 0)
    return out


def ideales_metadatos(tipo: str, familia: str, conteo_tipos: dict[str, int], familias: dict[str, str]) -> list[int]:
    """Relevancias de todos los documentos relevantes del corpus para el orden ideal del nDCG por metadatos."""
    n_tipo = conteo_tipos.get(tipo, 0)
    n_fam = sum(n for t, n in conteo_tipos.items() if familias.get(t, t) == familia) - n_tipo
    return [2] * n_tipo + [1] * max(0, n_fam)


def metricas_graduadas(ids: list[str], juicios: dict[str, int], k: int = 5) -> dict:
    """nDCG@k y P@k con juicios humanos. Los documentos no juzgados cuentan como 0 (supuesto conservador);
    `cobertura` dice qué fracción del top k estaba juzgada, para saber cuánto pesa ese supuesto."""
    rels = [juicios.get(d, 0) for d in ids]
    return {"ndcg5": m.ndcg_at_k(rels, k, list(juicios.values())), "p5": m.precision_at_k(rels, k),
            "cobertura": sum(1 for d in ids[:k] if d in juicios) / k}


def precision_por_faceta(ids: list[str], facetas: dict[str, dict[str, bool]], k: int = 5) -> dict:
    """P@k por faceta del juicio humano: fracción del top k marcada "sí" en mismo delito y, por separado, en mismo
    problema procesal (lo no marcado cuenta como "no"). None si el anotador no marcó esa faceta en esta consulta."""
    out = {}
    for faceta in ("mismo_delito", "mismo_problema_procesal"):
        if any(faceta in v for v in facetas.values()):
            out[f"p5_{faceta}"] = sum(bool(facetas.get(d, {}).get(faceta)) for d in ids[:k]) / k
    return out


def ranking_knn(vecinos: list, n: int = 10) -> list[str]:
    """Línea base k-NN: tipos ordenados por cuántas de las n sentencias más cercanas (búsqueda densa) los
    tienen; empates por similitud acumulada. El primero es el "tipo mayoritario"."""
    cuenta: Counter = Counter()
    sim: dict[str, float] = {}
    for c in vecinos[:n]:
        cuenta[c.tipo] += 1
        sim[c.tipo] = sim.get(c.tipo, 0.0) + c.similitud
    return sorted(cuenta, key=lambda t: (-cuenta[t], -sim[t]))


def ranking_categorias(comp: pd.DataFrame, pesos: PesosClasificador) -> list[str]:
    """Categorías ordenadas por score híbrido (mismo orden estable que usa la app)."""
    if comp.empty:
        return []
    orden = np.argsort(-puntuar(comp, pesos), kind="stable")
    return comp["tipo"].to_numpy()[orden].tolist()


def _fila_proporcion(nombre_col: str, valores: list[float]) -> dict:
    x = [v for v in valores if not (isinstance(v, float) and np.isnan(v))]
    if not x:
        return {nombre_col: float("nan"), f"{nombre_col} IC95": "—"}
    r = m.proporcion_con_ic(x)
    return {nombre_col: r["valor"], f"{nombre_col} IC95": f"[{r['ic_inf']:.3f}, {r['ic_sup']:.3f}]"}


def _fila_promedio(nombre_col: str, valores: list[float]) -> dict:
    if not valores:
        return {nombre_col: float("nan"), f"{nombre_col} IC95": "—"}
    r = m.promedio_con_ic(valores, semilla=config.EVAL_SEED)
    return {nombre_col: r["valor"], f"{nombre_col} IC95": f"[{r['ic_inf']:.3f}, {r['ic_sup']:.3f}]"}


def _fila_diferencia(a: list[float], b: list[float]) -> dict:
    d = m.bootstrap_diferencia_pareada(a, b, config.EVAL_BOOTSTRAP, config.EVAL_SEED)
    mde = m.efecto_minimo_detectable(a, b)
    return {"Δ": d["diferencia"], "Δ IC95": f"[{d['ic_inf']:+.3f}, {d['ic_sup']:+.3f}]",
            "¿significativa?": "sí" if d["significativa"] else "no", "gana A / B / empate":
            f"{d['gana_a']} / {d['gana_b']} / {d['empates']}",
            "efecto mínimo detectable": f"±{mde:.3f}" if mde is not None else "— (sin variación)"}


def auc_roc(positivos: list[float], negativos: list[float]) -> float:
    """Área bajo la curva ROC = probabilidad de que un positivo tenga puntaje mayor que un negativo
    (estadístico de Mann-Whitney; empates cuentan 1/2). 0.5 = azar, 1 = separación perfecta."""
    if not positivos or not negativos:
        return float("nan")
    gana = sum((p > n) + 0.5 * (p == n) for p in positivos for n in negativos)
    return gana / (len(positivos) * len(negativos))


# --------------------------------------------------------------------------------------------------------------
# Malla de pesos
# --------------------------------------------------------------------------------------------------------------


def malla_pesos(paso: float = 0.05, n: int = len(COMPONENTES)) -> np.ndarray:
    """Todas las combinaciones de n pesos ≥ 0 múltiplos de `paso` que suman 1 (con paso 0.05 y 5 pesos:
    C(24, 4) = 10,626 combinaciones)."""
    partes = int(round(1 / paso))
    filas = []
    for cortes in itertools.combinations(range(partes + n - 1), n - 1):
        prev, fila = -1, []
        for c in cortes:
            fila.append(c - prev - 1)
            prev = c
        fila.append(partes + n - 2 - prev)
        filas.append(fila)
    return np.array(filas, dtype=float) / partes


@dataclass
class CasoMalla:
    """Lo que la malla necesita de una consulta: señales de los candidatos y qué candidato es correcto."""

    F: np.ndarray            # (candidatos × 5) señales en el orden de COMPONENTES
    penal: np.ndarray        # (candidatos,) producto de penalizaciones activas
    es_tipo: np.ndarray      # (candidatos,) bool: la categoría es el tipo correcto
    es_familia: np.ndarray   # (candidatos,) bool: la categoría es de la familia correcta


def caso_malla(comp: pd.DataFrame, verdad_tipo: str, verdad_familia: str, familias: dict[str, str],
               pesos_base: PesosClasificador) -> CasoMalla:
    penal = np.ones(len(comp))
    if pesos_base.penal_longitud:
        penal *= comp["penal_longitud"].to_numpy(dtype=float)
    if pesos_base.penal_tokens:
        penal *= comp["penal_tokens"].to_numpy(dtype=float)
    tipos = comp["tipo"].tolist()
    return CasoMalla(comp[list(COMPONENTES)].to_numpy(dtype=float), penal,
                     np.array([t == verdad_tipo for t in tipos]),
                     np.array([familia_de_categoria(t, familias) == verdad_familia for t in tipos]))


def evaluar_malla(casos: list[CasoMalla], W: np.ndarray, k: int = 3) -> dict[str, np.ndarray]:
    """Para cada combinación de pesos (filas de W), el promedio entre consultas de Hit@k (tipo y familia) y
    top-1. Vectorizado: score = (F · wᵀ) × penalización, orden estable como en la app."""
    tot = {"hit3_tipo": np.zeros(len(W)), "hit3_familia": np.zeros(len(W)), "top1_tipo": np.zeros(len(W)),
           "top1_familia": np.zeros(len(W))}
    for c in casos:
        if len(c.F) == 0:
            continue
        S = (c.F @ W.T) * c.penal[:, None]                    # candidatos × combinaciones
        orden = np.argsort(-S, axis=0, kind="stable")[:k]    # k × combinaciones
        tot["hit3_tipo"] += c.es_tipo[orden].any(axis=0)
        tot["hit3_familia"] += c.es_familia[orden].any(axis=0)
        tot["top1_tipo"] += c.es_tipo[orden[0]]
        tot["top1_familia"] += c.es_familia[orden[0]]
    n = max(1, len(casos))
    return {k_: v / n for k_, v in tot.items()}


# --------------------------------------------------------------------------------------------------------------
# Caché de LLM y contador de llamadas
# --------------------------------------------------------------------------------------------------------------


class LLMConCache:
    """Envuelve un cliente de LLM: guarda cada respuesta en un JSONL indexado por el hash de (modelo,
    parámetros, prompt). Con temperatura 0 y semilla fija, repetir la misma llamada daría lo mismo; la caché
    evita pagar horas de GPU otra vez y permite reanudar una corrida."""

    def __init__(self, cliente, path: Path | None = config.EVAL_DIR / "cache" / "llm.jsonl"):
        self.cliente = cliente
        self.settings = cliente.settings
        self.path = path
        self.memoria: dict[str, str] = {}
        self.llamadas = 0
        self.aciertos = 0
        if path and path.exists():
            for linea in path.read_text(encoding="utf-8").splitlines():
                if linea.strip():
                    d = json.loads(linea)
                    self.memoria[d["clave"]] = d["respuesta"]

    def _clave(self, prompt: str, json_mode: bool = False) -> str:
        s = self.settings
        base = json.dumps([s.provider, s.model, s.temperature, s.max_tokens, s.num_ctx,
                           getattr(s, "seed", None), json_mode, prompt], ensure_ascii=False)
        return hashlib.sha256(base.encode()).hexdigest()

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        clave = self._clave(prompt, json_mode)
        self.llamadas += 1
        if clave in self.memoria:
            self.aciertos += 1
            return self.memoria[clave]
        resp = self.cliente.generate(prompt, json_mode=json_mode) if json_mode else self.cliente.generate(prompt)
        self.memoria[clave] = resp
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"clave": clave, "respuesta": resp}, ensure_ascii=False) + "\n")
        return resp

    def stream(self, prompt: str, json_mode: bool = False):
        yield self.generate(prompt, json_mode)


class LLMContador:
    """Cuenta llamadas al LLM sin alterar nada (para la métrica de llamadas por consulta)."""

    def __init__(self, cliente):
        self.cliente = cliente
        self.settings = cliente.settings
        self.llamadas = 0

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        self.llamadas += 1
        return self.cliente.generate(prompt, json_mode=json_mode)

    def stream(self, prompt: str, json_mode: bool = False):
        self.llamadas += 1
        yield from self.cliente.stream(prompt, json_mode)


# --------------------------------------------------------------------------------------------------------------
# Entorno (carga de la base, el clasificador y los datos de evaluación)
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Preparada:
    consulta: Consulta
    q: np.ndarray
    conceptos: str
    lexica: str


@dataclass
class Entorno:
    store: object
    clasificador: object
    familias: dict[str, str]
    consultas: list[Consulta]
    conceptos: dict[str, str]
    juicios: dict[str, dict[str, int]]
    corrida: Corrida
    preparadas: list[Preparada] = field(default_factory=list)
    facetas: dict[str, dict[str, dict[str, bool]]] = field(default_factory=dict)  # mismo delito / problema procesal
    tiempos_reranker: list[float] = field(default_factory=list)
    fuente_juicios: str = "juicio humano"   # o la referencia automática

    @property
    def doc_tipo(self) -> dict[str, str]:
        return self.store.corpus.set_index("id")["tipo"].to_dict()

    @property
    def conteo_tipos(self) -> dict[str, int]:
        return self.store.corpus["tipo"].value_counts().to_dict()


def clave_conceptos(c: Consulta) -> str:
    """Clave de caché: texto de la consulta + texto del prompt de conceptos (si cambia cualquiera, se recalcula)."""
    return hashlib.sha256(f"{prompts.prompt_conceptos()}|{c.consulta}".encode()).hexdigest()[:16]


def leer_conceptos(path: Path = config.CONCEPTOS_CACHE_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def conceptos_de(consultas: list[Consulta], cache: dict) -> tuple[dict[str, str], list[str]]:
    """Conceptos clave en caché por consulta; si faltan (o la consulta cambió), se usa la consulta completa
    (lo mismo que hace la app cuando el LLM falla) y se devuelve la lista de ids sin conceptos."""
    out, faltan = {}, []
    for c in consultas:
        d = cache.get(c.id)
        if d and d.get("clave") == clave_conceptos(c):
            out[c.id] = d["conceptos"]
        else:
            out[c.id] = c.consulta
            faltan.append(c.id)
    return out, faltan


def cargar_entorno(comando: str, particion: str | None, ruta_consultas: Path = config.CONSULTAS_PATH,
                   parametros: dict | None = None, log: Callable[[str], None] = print,
                   con_store: bool = True) -> Entorno:
    """Carga consultas (validadas contra el corpus), familias, juicios, conceptos en caché, la base y el
    clasificador. Marca la corrida como borrador si alguna consulta lo es."""
    from ..datos.corpus import load_corpus
    from .conjuntos import cargar_juicios, cargar_todas, facetas_por_par, relevancia_por_par, verificar_fuga
    from .familias import cargar_familias
    from .referencias import CONSENSO, JUICIOS_AUTO_PATH, leer_validadas

    corrida = Corrida(comando, parametros={"particion": particion, **(parametros or {})})
    store = clasificador = None
    if con_store:
        from ..clasificador import construir_clasificador
        from ..vectorstore import SentenciasStore

        log("Cargando la base de sentencias...")
        store = SentenciasStore(log=lambda _m: None)
        corpus = store.corpus
        log("Cargando el clasificador...")
        clasificador = construir_clasificador(corpus["tipo"].unique().tolist())
    else:
        corpus = load_corpus()
    familias = cargar_familias(corpus["tipo"].unique().tolist())
    todas = cargar_todas(ruta_consultas, corpus=corpus, familias=familias, permitir_vacias=True)
    vacias = [c.id for c in todas if not c.consulta.strip()]
    if vacias:
        corrida.advertir(f"{len(vacias)} consultas sin redactar se omiten: {', '.join(vacias[:10])}"
                         f"{'...' if len(vacias) > 10 else ''}")
    consultas = [c for c in todas if c.consulta.strip() and (particion in (None, "todas") or c.particion == particion)]
    validadas = leer_validadas()
    if validadas is not None:
        # sin revisión humana, solo cuentan las consultas que pasaron la validación automática (`referencias`)
        descartadas = [c.id for c in consultas if not validadas.get(c.id, False)]
        consultas = [c for c in consultas if validadas.get(c.id, False)]
        for c in consultas:
            c.borrador, c.extra["validada"] = False, True
        corrida.advertir(f"Consultas validadas automáticamente (comprobaciones de la guía + jueces LLM): "
                         f"{len(consultas)}; descartadas: {len(descartadas)}"
                         + (f" ({', '.join(descartadas[:10])}{'...' if len(descartadas) > 10 else ''})." if descartadas else "."))
    if particion in ("prueba", "todas"):
        from .conjuntos import exigir_revisadas

        exigir_revisadas(consultas)
    if any(c.borrador for c in consultas):
        corrida.borrador = True
        corrida.advertir("Hay consultas en borrador: esta corrida NO es reportable.")
    fugas = verificar_fuga(consultas, corpus)
    if fugas:
        corrida.advertir(f"{len(fugas)} consultas comparten más de 6 palabras seguidas con su sentencia fuente "
                         f"(fuga): {', '.join(sorted(fugas)[:10])}. Corre `validar` para verlas.")
    ids = {c.id for c in todas}
    # Sin anotadores humanos, la relevancia es la referencia automática (`referencias`)
    tabla_juicios = cargar_juicios(JUICIOS_AUTO_PATH, ids)
    tabla_juicios = tabla_juicios[tabla_juicios["anotador"] == CONSENSO]
    fuente = ("referencia automática (mismo delito por la categoría del STJ; mismo problema procesal por mayoría "
              "de las reglas y el juez LLM)")
    juicios = relevancia_por_par(tabla_juicios)
    conceptos, faltan = conceptos_de(consultas, leer_conceptos())
    if faltan:
        corrida.advertir(f"{len(faltan)} consultas sin conceptos en caché (se usa la consulta completa). "
                         "Corre `conceptos` primero para reproducir la app.")
    corrida.extra["n_consultas"] = len(consultas)
    corrida.extra["nivel_clasificacion"] = config.NIVEL_CLASIFICACION
    corrida.extra["prompt_conceptos"] = config.PROMPT_CONCEPTOS_VERSION
    corrida.extra["materias_activas"] = list(config.MATERIAS_ACTIVAS)
    corrida.extra["fuente_juicios"] = fuente
    return Entorno(store, clasificador, familias, consultas, conceptos, juicios, corrida,
                   facetas=facetas_por_par(tabla_juicios), fuente_juicios=fuente)


def preparar(env: Entorno) -> list[Preparada]:
    """Embedding de cada consulta y texto léxico (consulta + conceptos), igual que en la app."""
    if env.preparadas:
        return env.preparadas
    from ..embeddings import embed_texts

    if not env.consultas:
        return []
    embs = embed_texts([c.consulta for c in env.consultas], kind="query")
    env.preparadas = [Preparada(c, e, env.conceptos[c.id], f"{c.consulta} {env.conceptos[c.id]}")
                      for c, e in zip(env.consultas, embs)]
    return env.preparadas


# --------------------------------------------------------------------------------------------------------------
# Recuperación y clasificación
# --------------------------------------------------------------------------------------------------------------


def _clasificacion(env: Entorno, p: Preparada, rrf_k: int | None = None, excluir: set | None = None,
                   pesos: PesosClasificador | None = None):
    amplios = env.store.buscar(p.consulta.consulta, query_embedding=p.q, consulta_lexica=p.lexica, rrf_k=rrf_k,
                               excluir=excluir)
    comp, _ = env.clasificador.componentes(p.consulta.consulta, p.conceptos, p.q, recuperados=amplios)
    return amplios, comp, ranking_categorias(comp, pesos or PesosClasificador.desde_config())


def _lista_pipeline(env: Entorno, p: Preparada, ranking: list[str], amplios: list, n_filtro: int,
                    rrf_k: int | None, excluir: set | None = None, reranker: str | None = None) -> list[str]:
    """Lista final de candidatos como la arma la app: filtro con las `n_filtro` primeras categorías y, si da
    pocos, se completa con la búsqueda amplia (`amplios`). 0 = sin filtro. `reranker`: reordena con el
    cross-encoder (y anota su tiempo en `env.tiempos_reranker`)."""
    from ..pipeline import combinar_candidatos

    if n_filtro == 0:
        return [c.doc_id for c in amplios]
    filtro = [t for c in ranking[:n_filtro] for t in env.clasificador.tipos_de(c)]
    estrictos = env.store.buscar(p.consulta.consulta, tipos=filtro, query_embedding=p.q, consulta_lexica=p.lexica,
                                 rrf_k=rrf_k, excluir=excluir)
    candidatos, _ = combinar_candidatos(estrictos, amplios, config.RAG_NUM_RESULTS_DESIRED)
    candidatos = candidatos[:config.RAG_NUM_DOCS_TO_FETCH]
    if reranker:
        from ..reranker import reordenar

        t0 = time.time()
        candidatos = reordenar(p.consulta.consulta, candidatos,
                               lambda d: env.store.fragmento_mas_similar(d, p.q, 1500), nombre=reranker)
        env.tiempos_reranker.append(time.time() - t0)
    return [c.doc_id for c, _ in candidatos]


# Variante experimental: la app + re-ranking con cross-encoder (bloque 5). El modelo se puede cambiar con
# COPILOTO_RERANKER; si está vacío se usa este.
RERANKER_EXPERIMENTO = "BAAI/bge-reranker-v2-m3"
VARIANTE_RERANKER = "RRF k=60 + filtro top-3 + re-ranker"

VARIANTES_RECUPERACION = [
    # (nombre, modo, rrf_k, categorías en el filtro; 0 = sin filtro)
    ("Solo BM25", "lexica", 60, 0),
    ("Solo embeddings", "densa", 60, 0),
    ("RRF k=20, sin filtro", "hibrida", 20, 0),
    ("RRF k=60, sin filtro", "hibrida", 60, 0),
    ("RRF k=100, sin filtro", "hibrida", 100, 0),
    ("RRF k=60 + filtro top-1", "hibrida", 60, 1),
    ("RRF k=60 + filtro top-3 (app)", "hibrida", 60, 3),
    ("RRF k=60 + filtro top-5", "hibrida", 60, 5),
    ("RRF k=20 + filtro top-3", "hibrida", 20, 3),
    ("RRF k=100 + filtro top-3", "hibrida", 100, 3),
    (VARIANTE_RERANKER, "hibrida", 60, 3),
]


def _resumen_cls(nombre: str, rs: list[dict]) -> dict:
    fila = {"variante": nombre, "n": len(rs)}
    for col, key in [("Hit@3 tipo", "hit3_tipo"), ("Hit@3 familia", "hit3_familia"),
                     ("Top-1 tipo", "top1_tipo"), ("Top-1 familia", "top1_familia")]:
        fila.update(_fila_proporcion(col, [r[key] for r in rs]))
    por_tipo = rs and not any(r["pred_tipo"].startswith("penal/familia/") for r in rs)
    fila["F1 macro tipo"] = m.f1_macro([r["tipo"] for r in rs], [r["pred_tipo"] for r in rs]) \
        if por_tipo else float("nan")  # a nivel familia la predicción no es un tipo
    fila["F1 macro familia"] = m.f1_macro([r["familia"] for r in rs], [r["pred_familia"] for r in rs]) \
        if rs else float("nan")
    return fila


def experimento_recuperacion(env: Entorno, log: Callable[[str], None] = print) -> Corrida:
    """Líneas base de recuperación, efecto del filtro, k de RRF y clasificador k-NN (sección 6.3).

    Leave-one-out en todo el conjunto A: la sentencia fuente se excluye de la búsqueda que alimenta el voto del
    clasificador y del k-NN, y de las listas con que se calculan nDCG@5 y P@5 por metadatos (que miden "otros
    precedentes del mismo tipo"). Solo Hit@k y MRR buscan la sentencia fuente en la lista final, porque es el
    objetivo de esa métrica. La clasificación con la fuente incluida queda como tabla de diagnóstico."""
    corrida = env.corrida
    preparadas = preparar(env)
    conocidas = [p for p in preparadas if p.consulta.documento_conocido]
    doc_tipo, conteo = env.doc_tipo, env.conteo_tipos
    tipo_unico = lambda t: [t]  # noqa: E731

    # --- Clasificación ---
    hib = "Híbrido (app)"
    res = {k: [] for k in ("hib", "knn", "hib_diag", "knn_diag")}
    errores = []
    log(f"Clasificación: {len(conocidas)} consultas con documento conocido...")
    for p in conocidas:
        c = p.consulta
        sin = {c.doc_id_fuente}
        _, _, rk = _clasificacion(env, p, excluir=sin)
        _, _, rk_diag = _clasificacion(env, p)
        vec = env.store.buscar(c.consulta, query_embedding=p.q, modo="densa", num_docs=10, excluir=sin)
        vec_diag = env.store.buscar(c.consulta, query_embedding=p.q, modo="densa", num_docs=10)
        for clave_, ranking, tipos_de in (("hib", rk, env.clasificador.tipos_de), ("knn", ranking_knn(vec), tipo_unico),
                                          ("hib_diag", rk_diag, env.clasificador.tipos_de),
                                          ("knn_diag", ranking_knn(vec_diag), tipo_unico)):
            r = resumen_categorias(c.tipo, c.familia, ranking, tipos_de, env.familias)
            r.update(id=c.id, tipo=c.tipo, familia=c.familia, top3=ranking[:3])
            res[clave_].append(r)
        if not res["hib"][-1]["hit3_familia"]:
            errores.append({"consulta": c.id, "partición": c.particion, "tipo correcto": c.tipo,
                            "familia": c.familia, "top-3": " · ".join(res["hib"][-1]["top3"])})

    corrida.tabla(
        "Clasificación de la consulta",
        "Hit@3 = la categoría correcta queda dentro del filtro de 3 categorías (si no, ninguna etapa posterior la "
        "recupera). La sentencia de la que se redactó la consulta no participa (leave-one-out). IC95 de Wilson; "
        "F1 macro sobre la predicción top-1. k-NN = tipo mayoritario de las 10 sentencias más cercanas.",
        pd.DataFrame([_resumen_cls(hib, res["hib"]), _resumen_cls("k-NN 10 (línea base)", res["knn"])]))
    corrida.tabla(
        "Diagnóstico: clasificación con la sentencia fuente incluida",
        "Solo diagnóstico (no es la métrica): cuánto se inflaría la exactitud si la sentencia fuente votara por su "
        "propio tipo.", pd.DataFrame([_resumen_cls(f"{hib}, con fuente", res["hib_diag"]),
                                      _resumen_cls("k-NN 10, con fuente", res["knn_diag"])]), diagnostico=True)
    if errores:
        corrida.tabla("Errores de clasificación", "Consultas cuya familia correcta quedó fuera del top-3.",
                      pd.DataFrame(errores))
    if res["hib"]:
        cm = m.matriz_confusion([r["familia"] for r in res["hib"]], [r["pred_familia"] for r in res["hib"]])
        cm = cm.loc[(cm.sum(axis=1) > 0) | (cm.sum(axis=0) > 0)]
        corrida.tabla("Matriz de confusión por familia (top-1)",
                      "Filas = familia correcta, columnas = familia predicha. La diagonal son aciertos.",
                      cm.reset_index())

    # --- Recuperación ---
    log("Recuperación: variantes de búsqueda...")
    res_rec: dict[str, list[dict]] = {}
    for nombre, modo, k, n_filtro in VARIANTES_RECUPERACION:
        filas = []
        for p in preparadas:
            c = p.consulta
            if c.sin_respuesta:
                continue
            sin = {c.doc_id_fuente} if c.documento_conocido else None

            def lista(excluir):
                if modo != "hibrida":
                    return [x.doc_id for x in env.store.buscar(c.consulta, query_embedding=p.q, modo=modo, rrf_k=k,
                                                               consulta_lexica=p.lexica, excluir=excluir)]
                amplios = env.store.buscar(c.consulta, query_embedding=p.q, consulta_lexica=p.lexica, rrf_k=k,
                                           excluir=excluir)
                _, _, rk = _clasificacion(env, p, rrf_k=k, excluir=sin)  # el voto nunca incluye la fuente
                rr = (config.RERANKER or RERANKER_EXPERIMENTO) if nombre == VARIANTE_RERANKER else None
                return _lista_pipeline(env, p, rk, amplios, n_filtro, k, excluir, reranker=rr)

            fila = {"id": c.id}
            if c.documento_conocido:
                fila.update(metricas_documento(lista(None), c.doc_id_fuente))
                ids_sin = lista(sin)
                rels = relevancias_metadatos(ids_sin, c.tipo, c.familia, doc_tipo, env.familias)
                ideales = ideales_metadatos(c.tipo, c.familia, {**conteo, c.tipo: conteo.get(c.tipo, 1) - 1},
                                            env.familias)
                fila["ndcg5_meta"] = m.ndcg_at_k(rels, 5, ideales)
                fila["p5_meta"] = m.precision_at_k(rels, 5, umbral=2)
            if c.id in env.juicios:
                ids_jz = lista(None)
                fila.update(metricas_graduadas(ids_jz, env.juicios[c.id]))
                fila.update(precision_por_faceta(ids_jz, env.facetas.get(c.id, {})))
            filas.append(fila)
        res_rec[nombre] = filas

    tabla_doc, tabla_juicios = [], []
    for nombre, filas in res_rec.items():
        doc = [f for f in filas if "hit5" in f]
        fila = {"variante": nombre, "n": len(doc)}
        fila.update(_fila_proporcion("Hit@1", [f["hit1"] for f in doc]))
        fila.update(_fila_proporcion("Hit@5", [f["hit5"] for f in doc]))
        fila["Hit@10"] = float(np.mean([f["hit10"] for f in doc])) if doc else float("nan")
        fila.update(_fila_promedio("MRR", [f["rr"] for f in doc]))
        fila.update(_fila_promedio("nDCG@5 (metadatos)", [f["ndcg5_meta"] for f in doc]))
        fila["P@5 mismo tipo"] = float(np.mean([f["p5_meta"] for f in doc])) if doc else float("nan")
        tabla_doc.append(fila)
        jz = [f for f in filas if "ndcg5" in f]
        if jz:
            fj = {"variante": nombre, "n": len(jz)}
            fj.update(_fila_promedio("nDCG@5", [f["ndcg5"] for f in jz]))
            fj.update(_fila_promedio("P@5", [f["p5"] for f in jz]))
            fj["cobertura juicios top-5"] = float(np.mean([f["cobertura"] for f in jz]))
            for faceta in ("mismo_delito", "mismo_problema_procesal"):
                vals = [f[f"p5_{faceta}"] for f in jz if f.get(f"p5_{faceta}") is not None]
                fj[f"P@5 {faceta.replace('_', ' ')}"] = float(np.mean(vals)) if vals else float("nan")
            tabla_juicios.append(fj)
    corrida.tabla(
        "Recuperación (conjunto A)",
        "Hit@k = la sentencia de la que se redactó la consulta aparece en los k primeros; MRR = promedio de 1/rango "
        "(lista de hasta 30). nDCG@5 y P@5 por metadatos (2 = mismo tipo, 1 = misma familia) se calculan sin la "
        "sentencia fuente: miden si aparecen OTROS precedentes del mismo tipo; no sustituyen al juicio humano. "
        "IC95: Wilson para Hit, bootstrap (1,000) para MRR y nDCG.", pd.DataFrame(tabla_doc))
    if tabla_juicios:
        corrida.tabla("Relevancia juzgada",
                      f"Referencia: {env.fuente_juicios}. "
                      "nDCG@5 y P@5 (relevante = 1 o 2) con los juicios; los no juzgados cuentan 0. Las "
                      "consultas se redactaron a partir de sentencias: comparten vocabulario con ellas, lo que "
                      "favorece la búsqueda. P@5 por faceta: fracción del top 5 con el mismo delito o el mismo "
                      "problema procesal.",
                      pd.DataFrame(tabla_juicios))
    else:
        corrida.advertir("Sin juicios de relevancia (`referencias`): nDCG@5 y P@5 quedan por medir.")

    # --- Comparaciones pareadas clave ---
    comparaciones = []

    def comparar(a: str, b: str, metrica: str, etiqueta: str) -> None:
        fa = {f["id"]: f for f in res_rec[a] if metrica in f}
        fb = {f["id"]: f for f in res_rec[b] if metrica in f}
        comunes = sorted(set(fa) & set(fb))
        if comunes:
            comparaciones.append({"A": a, "B": b, "métrica": etiqueta, "n": len(comunes),
                                  **_fila_diferencia([fa[i][metrica] for i in comunes],
                                                     [fb[i][metrica] for i in comunes])})

    for base in ("Solo BM25", "Solo embeddings"):
        comparar("RRF k=60, sin filtro", base, "rr", "RR (documento fuente)")
        comparar("RRF k=60, sin filtro", base, "ndcg5_meta", "nDCG@5 (metadatos)")
        comparar("RRF k=60, sin filtro", base, "ndcg5", "nDCG@5 (juicios)")
    for metrica, etiqueta in (("hit5", "Hit@5 (documento fuente)"), ("ndcg5_meta", "nDCG@5 (metadatos)"),
                              ("ndcg5", "nDCG@5 (juicios)")):
        comparar("RRF k=60 + filtro top-3 (app)", "RRF k=60, sin filtro", metrica, etiqueta)
        comparar(VARIANTE_RERANKER, "RRF k=60 + filtro top-3 (app)", metrica, etiqueta)  # criterio: nDCG@5 juicios
    if env.tiempos_reranker:
        corrida.tabla("Latencia del re-ranker (segundos por consulta)",
                      f"Cross-encoder {config.RERANKER or RERANKER_EXPERIMENTO} sobre hasta "
                      f"{config.RAG_NUM_DOCS_TO_FETCH} candidatos; incluye la carga del modelo en la primera consulta.",
                      pd.DataFrame([{"n": len(env.tiempos_reranker), **m.percentiles(env.tiempos_reranker),
                                     "máximo": max(env.tiempos_reranker)}]))
    a, b = {r["id"]: r for r in res["hib"]}, {r["id"]: r for r in res["knn"]}
    for metrica in ("hit3_tipo", "hit3_familia"):
        comunes = sorted(set(a) & set(b))
        if comunes:
            comparaciones.append({"A": hib, "B": "k-NN 10", "métrica": metrica, "n": len(comunes),
                                  **_fila_diferencia([a[i][metrica] for i in comunes], [b[i][metrica] for i in comunes])})
    if comparaciones:
        corrida.tabla("Comparaciones pareadas",
                      "Δ = media(A − B) sobre las mismas consultas, IC95 bootstrap pareado. Una mejora se acepta solo "
                      "si el intervalo no incluye 0. Efecto mínimo detectable: la Δ más pequeña que esta n detectaría "
                      "(alfa 5 %, potencia 80 %); una Δ menor no significativa no prueba que no haya diferencia.",
                      pd.DataFrame(comparaciones))

    # --- Consultas sin respuesta ---
    sin_resp = [p for p in preparadas if p.consulta.sin_respuesta]
    if sin_resp and conocidas:
        corrida.tabla("Detección de consultas sin respuesta", *_tabla_sin_respuesta(env, sin_resp, conocidas))
    elif not sin_resp:
        corrida.advertir("No hay consultas sin respuesta redactadas: la detección de 'sin precedentes del mismo "
                         "tipo' queda por medir.")
    return corrida


def senales_sin_respuesta(tabla: pd.DataFrame, n_filtro: int = config.NUM_CATEGORIAS_FILTRO) -> dict[str, float]:
    """Mismas señales que usa la app para el aviso de cobertura (`clasificador.senales_coincidencia`)."""
    from ..clasificador import senales_coincidencia

    return senales_coincidencia(tabla, n_filtro)


def _tabla_sin_respuesta(env: Entorno, sin_resp: list[Preparada], conocidas: list[Preparada]):
    pesos = PesosClasificador.desde_config()

    def senales(p: Preparada) -> dict:
        amplios = env.store.buscar(p.consulta.consulta, query_embedding=p.q, consulta_lexica=p.lexica,
                                   excluir={p.consulta.doc_id_fuente} if p.consulta.doc_id_fuente else None)
        comp, _ = env.clasificador.componentes(p.consulta.consulta, p.conceptos, p.q, recuperados=amplios)
        return senales_sin_respuesta(env.clasificador.tabla_desde_componentes(comp, pesos))

    pos = [senales(p) for p in sin_resp]      # positivos: sin respuesta (señal baja = detectado)
    neg = [senales(p) for p in conocidas]
    filas = []
    for s in ("score_hibrido", "coseno", "kem_max"):
        # Detecta "sin respuesta" cuando la señal es BAJA; AUC con signo invertido.
        auc = auc_roc([-x[s] for x in pos], [-x[s] for x in neg])
        mejor = max(sorted({x[s] for x in pos + neg}),
                    key=lambda u: (np.mean([x[s] < u for x in pos]) + np.mean([x[s] >= u for x in neg])) / 2,
                    default=float("nan"))
        filas.append({"señal": s, "AUC": auc, "umbral sugerido (exactitud balanceada)": mejor,
                      "detección sin respuesta": float(np.mean([x[s] < mejor for x in pos])),
                      "falsa alarma en conocidas": float(np.mean([x[s] < mejor for x in neg])),
                      "n sin respuesta": len(pos), "n conocidas": len(neg)})
    desc = ("¿Qué tan bien separa cada señal las consultas sin tipo en el corpus de las que sí tienen? AUC 0.5 = "
            "azar. El umbral se elige en desarrollo y se configura en COPILOTO_UMBRAL_SIN_PRECEDENTES.")
    return desc, pd.DataFrame(filas)


# --------------------------------------------------------------------------------------------------------------
# Ablación y malla de pesos
# --------------------------------------------------------------------------------------------------------------


def _componentes_por_consulta(env: Entorno) -> list[tuple[Consulta, pd.DataFrame]]:
    """Señales del clasificador por consulta del conjunto A, sin la sentencia fuente en el voto."""
    out = []
    for p in preparar(env):
        c = p.consulta
        if not c.documento_conocido:
            continue
        _, comp, _ = _clasificacion(env, p, excluir={c.doc_id_fuente})
        out.append((c, comp))
    return out


def experimento_ablacion(env: Entorno, log: Callable[[str], None] = print) -> Corrida:
    """Quita un componente del clasificador a la vez y mide la diferencia pareada contra el clasificador
    completo. Si quitar un componente no empeora (Δ ≥ 0 o IC con 0), no está aportando en estos datos."""
    corrida = env.corrida
    log("Calculando componentes del clasificador por consulta...")
    datos = _componentes_por_consulta(env)
    completo = PesosClasificador.desde_config()

    def evaluar(pesos: PesosClasificador) -> dict[str, list[float]]:
        out = {k: [] for k in ("hit3_tipo", "hit3_familia", "top1_familia")}
        for c, comp in datos:
            r = resumen_categorias(c.tipo, c.familia, ranking_categorias(comp, pesos), env.clasificador.tipos_de,
                                   env.familias)
            for k in out:
                out[k].append(r[k])
        return out

    base = evaluar(completo)
    filas = [{"variante": "completo (v10)", "n": len(datos),
              **{f"{k}": float(np.mean(v)) if v else float("nan") for k, v in base.items()}}]
    for comp_nombre in (*COMPONENTES, *PENALIZACIONES):
        r = evaluar(completo.sin(comp_nombre))
        fila = {"variante": f"sin {comp_nombre}", "n": len(datos),
                **{k: float(np.mean(v)) if v else float("nan") for k, v in r.items()}}
        for k in ("hit3_tipo", "hit3_familia"):
            d = m.bootstrap_diferencia_pareada(r[k], base[k], config.EVAL_BOOTSTRAP, config.EVAL_SEED)
            fila[f"Δ {k} [IC95]"] = f"{d['diferencia']:+.3f} [{d['ic_inf']:+.3f}, {d['ic_sup']:+.3f}]"
            fila[f"Δ {k} significativa"] = "sí" if d["significativa"] else "no"
            mde = m.efecto_minimo_detectable(r[k], base[k])
            fila[f"Δ {k} mínima detectable"] = f"±{mde:.3f}" if mde is not None else "—"
        filas.append(fila)
    corrida.tabla(
        "Ablación del clasificador",
        "Cada fila apaga un componente (peso 0 o penalización desactivada). Δ = variante − completo, pareado por "
        "consulta, sin la sentencia fuente en el voto. Δ negativo significativo = el "
        "componente ayuda; Δ ≥ 0 = no aporta (o estorba) en estos datos.", pd.DataFrame(filas))

    todas = pd.concat([comp for _, comp in datos], ignore_index=True) if datos else pd.DataFrame()
    if len(todas) > 2:
        corr = todas[list(COMPONENTES)].corr().round(3)
        corrida.tabla("Correlación entre señales (todos los candidatos)",
                      "Pearson entre las señales del clasificador. Una correlación alta (p. ej. Jaccard–KEM) indica "
                      "redundancia: las dos miden casi lo mismo.", corr.reset_index(names="señal"))
    return corrida


def experimento_pesos(env_dev: Entorno, env_prueba: Entorno | None, objetivo: str = "hit3_familia",
                      paso: float = 0.05, top: int = 10, log: Callable[[str], None] = print) -> Corrida:
    """Búsqueda en malla de pesos (suman 1, paso 0.05) **solo en desarrollo**; el mejor se evalúa una vez en
    prueba contra los pesos v10. Elegir con prueba y reportar con prueba inflaría el resultado (sobreajuste)."""
    corrida = env_dev.corrida
    corrida.parametros.update(objetivo=objetivo, paso=paso)
    base = PesosClasificador.desde_config()
    W = malla_pesos(paso)
    log(f"Malla: {len(W):,} combinaciones de pesos...")
    casos = [caso_malla(comp, c.tipo, c.familia, env_dev.familias, base)
             for c, comp in _componentes_por_consulta(env_dev)]
    res = evaluar_malla(casos, W)
    secundario = "top1_familia" if objetivo != "top1_familia" else "hit3_tipo"
    orden = np.lexsort((-res[secundario], -res[objetivo]))
    v10 = evaluar_malla(casos, base.vector()[None, :])
    filas = [{"rango": "v10", **dict(zip(COMPONENTES, base.vector())), **{k: float(v[0]) for k, v in v10.items()}}]
    for r, i in enumerate(orden[:top], 1):
        filas.append({"rango": r, **dict(zip(COMPONENTES, W[i])), **{k: float(v[i]) for k, v in res.items()}})
    corrida.tabla(f"Mejores pesos en desarrollo (objetivo: {objetivo})",
                  f"n = {len(casos)} consultas de desarrollo. Con pocas consultas muchas combinaciones empatan; el "
                  "orden entre empates es por la métrica secundaria y luego por el orden de la malla.",
                  pd.DataFrame(filas))
    mejor = PesosClasificador(*W[orden[0]], base.penal_longitud, base.penal_tokens)
    corrida.extra["mejores_pesos"] = dict(zip(COMPONENTES, map(float, W[orden[0]])))

    if env_prueba is not None:
        log("Evaluando una sola vez en prueba (v10 vs. mejores de desarrollo)...")
        datos = _componentes_por_consulta(env_prueba)
        filas_p, por_variante = [], {}
        for nombre, pesos in (("v10", base), ("mejores de desarrollo", mejor)):
            rs = [resumen_categorias(c.tipo, c.familia, ranking_categorias(comp, pesos),
                                     env_prueba.clasificador.tipos_de, env_prueba.familias) for c, comp in datos]
            por_variante[nombre] = rs
            fila = {"pesos": nombre, "n": len(rs)}
            for col, k in (("Hit@3 tipo", "hit3_tipo"), ("Hit@3 familia", "hit3_familia"),
                           ("Top-1 familia", "top1_familia")):
                fila.update(_fila_proporcion(col, [r[k] for r in rs]))
            filas_p.append(fila)
        corrida.tabla("Resultado en prueba (una sola vez)",
                      "Pesos v10 contra los mejores encontrados en desarrollo, evaluados en la partición de prueba.",
                      pd.DataFrame(filas_p))
        if datos:
            difs = [{"métrica": k, "n": len(datos),
                     **_fila_diferencia([r[k] for r in por_variante["mejores de desarrollo"]],
                                        [r[k] for r in por_variante["v10"]])}
                    for k in ("hit3_tipo", "hit3_familia", "top1_familia")]
            corrida.tabla("Diferencia pareada en prueba (mejores − v10)",
                          "Si el IC incluye 0, los pesos manuales de v10 ya están cerca del óptimo para estos datos "
                          "y se conservan.", pd.DataFrame(difs))
        corrida.extra["particion_prueba_usada"] = True
    return corrida


# --------------------------------------------------------------------------------------------------------------
# Conceptos clave (LLM)
# --------------------------------------------------------------------------------------------------------------


def calcular_conceptos(consultas: list[Consulta], llm, path: Path = config.CONCEPTOS_CACHE_PATH,
                       rehacer: bool = False, log: Callable[[str], None] = print) -> dict:
    """Precalcula con el LLM los conceptos clave (paso 1 de la app) de cada consulta y los guarda en JSON.
    La clave incluye un hash del texto: si la consulta se edita, se recalcula."""
    from ..pipeline import limpiar_conceptos

    cache = leer_conceptos(path)
    nuevos = 0
    for c in consultas:
        if not c.consulta.strip():
            continue
        clave = clave_conceptos(c)
        if not rehacer and cache.get(c.id, {}).get("clave") == clave:
            continue
        resp = llm.generate(prompts.prompt_conceptos().format(texto_consulta=c.consulta))
        conceptos, ok = limpiar_conceptos(resp, c.consulta)
        cache[c.id] = {"clave": clave, "conceptos": conceptos, "ok": ok, "respuesta": resp,
                       "modelo": llm.settings.model, "prompt": config.PROMPT_CONCEPTOS_VERSION}
        nuevos += 1
        log(f"   {c.id}: {conceptos[:90]}{'' if ok else '  (falló: se usa la consulta)'}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Conceptos: {nuevos} nuevos, {len(cache)} en caché.")
    return cache


# --------------------------------------------------------------------------------------------------------------
# Citas de la síntesis: prompt v11 frente a v12
# --------------------------------------------------------------------------------------------------------------


def experimento_sintesis_citas(env: Entorno, cliente, max_consultas: int = 20, versiones: Iterable[str] = ("v12", "v13"),
                               log: Callable[[str], None] = print) -> Corrida:
    """¿Cita mejor la síntesis con un ejemplo de líneas citadas y una revisión final? Para cada consulta validada de
    la muestra estable por hash se corre la app completa con la síntesis v11 (línea base) y, con los MISMOS
    precedentes, se genera la síntesis de cada versión de `versiones`. Todas pasan por la verificación determinista de
    citas de la app; diferencia pareada por consulta con IC 95 % por bootstrap. Además se cuentan las síntesis que
    pronostican el resultado y las que copian el ejemplo del prompt (frases del ejemplo que no están en la consulta
    ni en las fichas): ninguna de las dos debe aparecer."""
    from ..pipeline import TITULO_BALANCE, Copiloto, verificar_citas
    from .robustez import _RE_PRONOSTICO

    versiones = list(versiones)
    corrida = env.corrida
    muestra = sorted((c for c in env.consultas if not c.sin_respuesta),
                     key=lambda c: hashlib.sha256(c.id.encode()).hexdigest())[:max_consultas]

    def copia(version: str, texto: str, fuente: str) -> bool:
        t, f = texto.lower(), fuente.lower()
        return any(fr in t and fr not in f for fr in prompts.FRASES_EJEMPLO_SINTESIS.get(version, ()))

    filas, version_app = [], config.PROMPT_SINTESIS_VERSION
    for i, c in enumerate(muestra, 1):
        resultado = None
        config.PROMPT_SINTESIS_VERSION = "v11"  # línea base fija, sea cual sea la de la app
        try:
            for ev in Copiloto(env.store, env.clasificador, cliente).analizar(c.consulta):
                if ev.tipo == "resultado":
                    resultado = ev.datos["resultado"]
        finally:
            config.PROMPT_SINTESIS_VERSION = version_app
        if resultado is None or len(resultado.precedentes) < 2 or not resultado.citas:
            log(f"[{i}/{len(muestra)}] {c.id}: sin síntesis (menos de 2 precedentes)")
            continue
        informes = "\n\n---\n\n".join(f"Precedente {p.numero} ({p.candidato.doc_id}):\n{p.informe}"
                                      for p in resultado.precedentes)
        sintesis_v11 = resultado.sintesis
        if sintesis_v11.startswith(TITULO_BALANCE):  # la lista por reglas no es texto del LLM
            sintesis_v11 = sintesis_v11.split("\n\n", 1)[-1]
        textos = [("v11", resultado.citas, sintesis_v11)]
        for v in versiones:
            texto = cliente.generate(prompts.prompt_sintesis(v).format(text_consulta=c.consulta,
                                                                       informes_precedentes=informes))
            textos.append((v, verificar_citas(texto, resultado.precedentes)[1], texto))
        for version, citas, texto in textos:
            n = max(citas["afirmaciones"], 1)
            filas.append({"id": c.id, "version": version, "afirmaciones": citas["afirmaciones"],
                          "con_cita_valida": citas["con_cita_valida"] / n, "sin_cita": citas["sin_cita"] / n,
                          "marcadas": citas["marcadas"] / n, "pronostico": bool(_RE_PRONOSTICO.search(texto)),
                          "copia_ejemplo": copia(version, texto, c.consulta + informes)})
        log(f"[{i}/{len(muestra)}] {c.id}: con cita válida "
            + " · ".join(f"{f['version']} {f['con_cita_valida']:.0%}" for f in filas[-len(textos):]))
    d = pd.DataFrame(filas, columns=["id", "version", "afirmaciones", "con_cita_valida", "sin_cita", "marcadas",
                                     "pronostico", "copia_ejemplo"])
    resumen = []
    for v in versiones:
        for clave, nombre in (("con_cita_valida", "afirmaciones con cita válida"), ("sin_cita", "afirmaciones sin cita"),
                              ("marcadas", "afirmaciones marcadas «verificar»")):
            base = d[d["version"] == "v11"][clave].tolist()
            otra = d[d["version"] == v][clave].tolist()
            dif = m.bootstrap_diferencia_pareada(otra, base)
            resumen.append({"versión": v, "medida (promedio por consulta)": nombre, "consultas": dif["n"],
                            "v11": round(float(np.mean(base)), 3) if base else float("nan"),
                            "versión probada": round(float(np.mean(otra)), 3) if otra else float("nan"),
                            "diferencia (versión − v11)": f"{dif['diferencia']:+.3f} [{dif['ic_inf']:+.3f}, "
                                                          f"{dif['ic_sup']:+.3f}]",
                            "significativa": "sí" if dif["significativa"] else "no"})
    corrida.tabla("Citas de la síntesis frente a la línea base v11",
                  "Mismas consultas validadas y mismos precedentes; verificación determinista de la app (cita un "
                  "precedente existente y, si menciona sentido o delito, coincide con la ficha). Diferencia pareada "
                  "por consulta con IC 95 % por bootstrap.", pd.DataFrame(resumen))
    corrida.tabla("Pronósticos, copias del ejemplo y volumen",
                  "La síntesis no debe pronosticar el resultado del caso ni copiar el ejemplo del prompt (frases del "
                  "ejemplo que no están en la consulta ni en las fichas).", pd.DataFrame([
                      {"versión": v, "consultas": int((d["version"] == v).sum()),
                       "afirmaciones": int(d[d["version"] == v]["afirmaciones"].sum()),
                       "síntesis con pronóstico": int(d[d["version"] == v]["pronostico"].sum()),
                       "síntesis que copian el ejemplo": int(d[d["version"] == v]["copia_ejemplo"].sum())}
                      for v in ["v11", *versiones]]))
    corrida.parametros.update(max_consultas=max_consultas, versiones=versiones, muestra="primeras por sha256(id)")
    return corrida


# --------------------------------------------------------------------------------------------------------------
# Los precedentes que ve el usuario
# --------------------------------------------------------------------------------------------------------------


def experimento_precedentes(env: Entorno, llm, log: Callable[[str], None] = print) -> Corrida:
    """¿Qué tan pertinentes son los precedentes que la app muestra? Para cada consulta validada con juicios se
    comparan, contra la referencia:
    - la búsqueda con filtro top-3 sin el orden por facetas (lo que mide `recuperacion`);
    - la lista real de la app (`pipeline.buscar_candidatos`, con el orden por familia y acto impugnado);
    - los 3 precedentes mostrados: los 3 primeros de esa lista sin QC_1, con QC_1 (la app) y con QC_1 más la regla
      de familia (solo candidatos de las familias de las 3 categorías del clasificador, que la app ya conoce).
    QC_1 se evalúa como en la app (ficha precalculada; sin ficha, el fragmento), hasta `Opciones.max_candidatos`.
    Los no juzgados cuentan 0; como los pares a juzgar no cubren por igual todas las listas, se reporta además la
    versión condensada (sin los no juzgados, Sakai 2007), que no favorece a la lista mejor juzgada. Diferencias
    pareadas con IC 95 % por bootstrap."""
    from ..fichas_precalculadas import ficha_guardada
    from ..pipeline import Opciones, buscar_candidatos, familias_de_categoria, parse_veredicto
    from .familias import cargar_familias

    corrida = env.corrida
    preparadas = [p for p in preparar(env) if not p.consulta.sin_respuesta and p.consulta.id in env.juicios]
    textos = env.store.corpus.set_index("id")["texto"].to_dict()
    tipos = env.store.corpus.set_index("id")["tipo"].to_dict()
    fam_tipo = cargar_familias(sorted(set(tipos.values())))
    max_cand = Opciones().max_candidatos
    variantes = ["filtro sin facetas", "app (filtro + facetas)", "mostrados sin QC_1", "mostrados con QC_1 (app)",
                 "mostrados con QC_1 + regla de familia"]
    filas, llamadas, todos_veredictos = [], 0, []
    for i, p in enumerate(preparadas, 1):
        c, juicios = p.consulta, env.juicios[p.consulta.id]
        amplios, _, rk = _clasificacion(env, p)
        lista_sin = _lista_pipeline(env, p, rk, amplios, config.NUM_CATEGORIAS_FILTRO, None)
        b = buscar_candidatos(env.store, env.clasificador, c.consulta, p.conceptos, p.q, config.RAG_NUM_RESULTS_DESIRED)
        lista_app = [cand.doc_id for cand, _ in b.candidatos]
        familias = set().union(*(familias_de_categoria(env.clasificador, cat) for cat in b.categorias))
        veredictos: dict[str, bool] = {}

        def qc1(doc: str) -> bool:
            nonlocal llamadas
            if doc not in veredictos:
                guardada = ficha_guardada(doc, textos[doc], llm.settings) if config.FICHAS_PRECALCULADAS else None
                contexto = (guardada.campos_markdown()[:config.QC1_MAX_CHARS] if guardada is not None
                            else env.store.fragmento_mas_similar(doc, p.q, config.QC1_MAX_CHARS))
                llamadas += 1
                v = parse_veredicto(llm.generate(prompts.prompt_qc1().format(texto_consulta=c.consulta,
                                                                            fragmento_documento=contexto)))
                veredictos[doc] = v is not False  # no interpretable = SI, como la app
            return veredictos[doc]

        def mostrados(condicion) -> list[str]:
            out = []
            for doc in lista_app[:max_cand]:
                if len(out) == config.RAG_NUM_RESULTS_DESIRED:
                    break
                if condicion(doc):
                    out.append(doc)
            return out

        listas = {
            "filtro sin facetas": lista_sin,
            "app (filtro + facetas)": lista_app,
            "mostrados sin QC_1": lista_app[:config.RAG_NUM_RESULTS_DESIRED],
            "mostrados con QC_1 (app)": mostrados(qc1),
            "mostrados con QC_1 + regla de familia": mostrados(
                lambda d: fam_tipo.get(tipos.get(d)) in familias and qc1(d)),
        }
        for nombre, ids in listas.items():
            r3, r5 = metricas_graduadas(ids, juicios, k=3), metricas_graduadas(ids, juicios, k=5)
            cond = [d for d in ids if d in juicios]  # condensada: solo los juzgados
            c3, c5 = metricas_graduadas(cond, juicios, k=3), metricas_graduadas(cond, juicios, k=5)
            filas.append({"id": c.id, "variante": nombre, "acto": b.acto_consulta is not None,
                          "ndcg3": r3["ndcg5"], "p3": r3["p5"], "cob3": r3["cobertura"],
                          "ndcg5": r5["ndcg5"], "p5": r5["p5"], "n_mostrados": min(len(ids), 3),
                          "ndcg3c": c3["ndcg5"], "p3c": c3["p5"], "ndcg5c": c5["ndcg5"]})
        todos_veredictos += list(veredictos.values())
        if i % 5 == 0:
            log(f"[{i}/{len(preparadas)}] llamadas a QC_1 sin caché o con caché: {llamadas}")
    d = pd.DataFrame(filas)
    resumen = []
    for v in variantes:
        x = d[d["variante"] == v]
        resumen.append({"variante": v, "consultas": len(x), "P@3": round(x["p3"].mean(), 3),
                        "nDCG@3": round(x["ndcg3"].mean(), 3), "nDCG@5": round(x["ndcg5"].mean(), 3)
                        if not v.startswith("mostrados") else float("nan"),
                        "P@3 condensada": round(x["p3c"].mean(), 3), "nDCG@3 condensada": round(x["ndcg3c"].mean(), 3),
                        "cobertura de juicios @3": round(x["cob3"].mean(), 3),
                        "consultas con menos de 3 mostrados": int((x["n_mostrados"] < 3).sum())})
    corrida.tabla("Precedentes que ve el usuario",
                  f"Referencia: {env.fuente_juicios}. P@3 = fracción de los 3 primeros con relevancia ≥ 1; nDCG@k con "
                  "las relevancias graduadas (2 = mismo delito y mismo problema procesal). Los no juzgados cuentan "
                  "0 (la cobertura dice cuántos estaban juzgados).", pd.DataFrame(resumen))
    comparaciones = []
    for a, bb, metr in (("app (filtro + facetas)", "filtro sin facetas", "ndcg5"),
                        ("app (filtro + facetas)", "filtro sin facetas", "ndcg5c"),
                        ("app (filtro + facetas)", "filtro sin facetas", "p3"),
                        ("app (filtro + facetas)", "filtro sin facetas", "p3c"),
                        ("mostrados con QC_1 (app)", "mostrados sin QC_1", "p3"),
                        ("mostrados con QC_1 (app)", "mostrados sin QC_1", "ndcg3"),
                        ("mostrados con QC_1 (app)", "mostrados sin QC_1", "p3c"),
                        ("mostrados con QC_1 + regla de familia", "mostrados con QC_1 (app)", "p3"),
                        ("mostrados con QC_1 + regla de familia", "mostrados con QC_1 (app)", "ndcg3"),
                        ("mostrados con QC_1 + regla de familia", "mostrados con QC_1 (app)", "p3c")):
        xa = d[d["variante"] == a].set_index("id")[metr]; xb = d[d["variante"] == bb].set_index("id")[metr]
        dif = m.bootstrap_diferencia_pareada(xa.tolist(), xb.loc[xa.index].tolist())
        etiqueta = {"ndcg5": "nDCG@5", "ndcg5c": "nDCG@5 condensada", "p3": "P@3", "p3c": "P@3 condensada",
                    "ndcg3": "nDCG@3"}[metr]
        comparaciones.append({"A": a, "B": bb, "métrica": etiqueta,
                              "consultas": dif["n"],
                              "diferencia (A − B)": f"{dif['diferencia']:+.3f} [{dif['ic_inf']:+.3f}, {dif['ic_sup']:+.3f}]",
                              "significativa": "sí" if dif["significativa"] else "no"})
    corrida.tabla("Comparaciones pareadas", "Mismas consultas; IC 95 % por bootstrap pareado.",
                  pd.DataFrame(comparaciones))
    por_acto = []
    for acto, etiqueta in ((True, "la consulta nombra un acto impugnado (orden por facetas)"),
                           (False, "no lo nombra (orden de la búsqueda)")):
        for v in ("mostrados sin QC_1", "mostrados con QC_1 (app)"):
            x = d[(d["variante"] == v) & (d["acto"] == acto)]
            por_acto.append({"consultas de este tipo": etiqueta, "variante": v, "n": len(x),
                             "P@3": round(x["p3"].mean(), 3) if len(x) else float("nan"),
                             "nDCG@3": round(x["ndcg3"].mean(), 3) if len(x) else float("nan")})
    corrida.tabla("QC_1 según el tipo de consulta",
                  "El orden por familia y acto impugnado solo se aplica si la consulta nombra el acto; sin él, QC_1 "
                  "podría pesar más.", pd.DataFrame(por_acto))
    corrida.parametros.update(max_candidatos=max_cand, llamadas_qc1=llamadas,
                              veredictos_no=sum(not v for v in todos_veredictos), veredictos=len(todos_veredictos))
    return corrida


# --------------------------------------------------------------------------------------------------------------
# Modo público (experimento version-web): búsqueda exacta sin ChromaDB y embeddings en media precisión
# --------------------------------------------------------------------------------------------------------------


def experimento_version_web(env: Entorno, log: Callable[[str], None] = print) -> Corrida:
    """¿Cambian los precedentes que ve el usuario en la versión web? En las mismas consultas validadas con juicios,
    todo en CPU, se cruzan la búsqueda densa (ChromaDB/HNSW, la local, o exacta con NumPy, sin base vectorial) y la
    precisión del modelo de embeddings (completa o media): la web usa NumPy y media precisión para caber en los
    2.7 GB de Streamlit Community Cloud. Se mide la lista de la app (`pipeline.buscar_candidatos`, con el orden por
    facetas): P@3, nDCG@3 y nDCG@5 contra la referencia, diferencias pareadas por bootstrap con la local y cuántas
    consultas muestran los mismos precedentes."""
    import copy

    from .. import embeddings as E
    from ..clasificador import construir_clasificador
    from ..pipeline import buscar_candidatos

    corrida = env.corrida
    preparadas = [p for p in preparar(env) if not p.consulta.sin_respuesta and p.consulta.id in env.juicios]
    web = copy.copy(env.store)  # el mismo índice y corpus, sin la colección de ChromaDB
    web.collection = None
    web.chunk_tipo = web.corpus.loc[web.chunk_doc, "tipo"].to_numpy()
    web.chunk_materia = web.corpus.loc[web.chunk_doc, "materia"].to_numpy()
    previo = config.EMBEDDING_MEDIA_PRECISION
    config.EMBEDDING_MEDIA_PRECISION = True
    E.get_model.cache_clear()
    try:
        clas_web = construir_clasificador(env.store.corpus["tipo"].unique().tolist())
        q_web = E.embed_texts([p.consulta.consulta for p in preparadas], kind="query")
    finally:
        config.EMBEDDING_MEDIA_PRECISION = previo
        E.get_model.cache_clear()
    k = config.RAG_NUM_RESULTS_DESIRED
    LOCAL = "local (ChromaDB, precisión completa)"
    variantes = {LOCAL: (env.store, env.clasificador, False), "ChromaDB, media precisión": (env.store, clas_web, True),
                 "NumPy, precisión completa": (web, env.clasificador, False),
                 "web (NumPy, media precisión)": (web, clas_web, True)}
    filas, coincidencias = [], []
    for i, (p, qw) in enumerate(zip(preparadas, q_web), 1):
        c, juicios = p.consulta, env.juicios[p.consulta.id]
        res = {}
        for nombre, (store, clas, media) in variantes.items():
            b = buscar_candidatos(store, clas, c.consulta, p.conceptos, qw if media else p.q, k)
            ids = [cand.doc_id for cand, _ in b.candidatos]
            res[nombre] = (ids, b.categorias)
            r3, r5 = metricas_graduadas(ids, juicios, k=3), metricas_graduadas(ids, juicios, k=5)
            filas.append({"id": c.id, "variante": nombre, "p3": r3["p5"], "ndcg3": r3["ndcg5"], "ndcg5": r5["ndcg5"],
                          "cob3": r3["cobertura"]})
        for nombre in list(variantes)[1:]:
            coincidencias.append({"id": c.id, "variante": nombre,
                                  "orden": res[nombre][0][:3] == res[LOCAL][0][:3],
                                  "conjunto": set(res[nombre][0][:3]) == set(res[LOCAL][0][:3]),
                                  "categorias": res[nombre][1] == res[LOCAL][1],
                                  "coseno": float(np.dot(p.q, qw))})
        if i % 10 == 0:
            log(f"[{i}/{len(preparadas)}]")
    d, co = pd.DataFrame(filas), pd.DataFrame(coincidencias)
    corrida.tabla("Precedentes que ve el usuario según la búsqueda densa y la precisión de los embeddings",
                  f"Referencia: {env.fuente_juicios}. Lista de la app con el orden por facetas (sin QC_1, como la app), "
                  "todo en CPU. Los no juzgados cuentan 0.", pd.DataFrame([
                      {"variante": v, "consultas": int((d["variante"] == v).sum()),
                       "P@3": round(d[d["variante"] == v]["p3"].mean(), 3),
                       "nDCG@3": round(d[d["variante"] == v]["ndcg3"].mean(), 3),
                       "nDCG@5": round(d[d["variante"] == v]["ndcg5"].mean(), 3),
                       "cobertura de juicios @3": round(d[d["variante"] == v]["cob3"].mean(), 3)} for v in variantes]))
    comparaciones = []
    for v in list(variantes)[1:]:
        for metr, etiqueta in (("p3", "P@3"), ("ndcg3", "nDCG@3"), ("ndcg5", "nDCG@5")):
            xa = d[d["variante"] == v].set_index("id")[metr]
            xb = d[d["variante"] == LOCAL].set_index("id")[metr]
            dif = m.bootstrap_diferencia_pareada(xa.tolist(), xb.loc[xa.index].tolist())
            comparaciones.append({"variante": v, "métrica": etiqueta, "consultas": dif["n"],
                                  "diferencia (variante − local)": f"{dif['diferencia']:+.3f} [{dif['ic_inf']:+.3f}, "
                                                                   f"{dif['ic_sup']:+.3f}]",
                                  "significativa": "sí" if dif["significativa"] else "no"})
    corrida.tabla("Comparaciones pareadas con la local", "Mismas consultas; IC 95 % por bootstrap pareado.",
                  pd.DataFrame(comparaciones))
    corrida.tabla("Coincidencia con la local", "Consultas en que la variante muestra los mismos 3 precedentes que la "
                  "local o filtra por las mismas categorías; coseno entre el embedding de la consulta en precisión "
                  "completa y en media precisión.", pd.DataFrame([{
                      "variante": v, "consultas": int((co["variante"] == v).sum()),
                      "mismos 3 en el mismo orden": int(co[co["variante"] == v]["orden"].sum()),
                      "mismos 3": int(co[co["variante"] == v]["conjunto"].sum()),
                      "mismas categorías del filtro": int(co[co["variante"] == v]["categorias"].sum()),
                      "coseno mínimo": round(co["coseno"].min(), 5)} for v in list(variantes)[1:]]))
    return corrida


def experimento_version_web_llm(env: Entorno, local, web, completa: bool = False,
                                log: Callable[[str], None] = print) -> Corrida:
    """¿Cambia lo que ve el usuario al pasar del LLM local (llama3.1:8b en Ollama) al de la versión web (Gemma 4 en
    Workers AI)? Con la base de la corrida (la de la web: búsqueda exacta y media precisión) y las mismas fichas
    precalculadas, se corre la app completa con cada LLM sobre las consultas validadas de la partición (muestra
    estable por hash, config.MUESTRA_CONSULTAS, salvo `completa`). El LLM interviene en los conceptos clave (que
    cambian la búsqueda) y en la síntesis. Se comparan P@3 y nDCG@3 de los precedentes mostrados (consultas con
    juicios), la proporción de afirmaciones de la síntesis con cita válida, las síntesis que pronostican el resultado
    y las llamadas al LLM; diferencias pareadas con IC 95 % por bootstrap. Sin tiempos: con la caché de respuestas
    no medirían la latencia del modelo."""
    from ..pipeline import Copiloto
    from .jueces import en_muestra
    from .robustez import _RE_PRONOSTICO

    corrida = env.corrida
    consultas = [c for c in env.consultas if not c.sin_respuesta
                 and (completa or en_muestra(c.id, config.MUESTRA_CONSULTAS))]
    variantes = {"local (llama3.1:8b)": local, "web (Gemma 4)": web}
    filas, sin_juicio = [], set()
    for i, c in enumerate(consultas, 1):
        ids_por_variante = {}
        for nombre, cliente in variantes.items():
            contador = LLMContador(cliente)
            resultado, errores = None, []
            for ev in Copiloto(env.store, env.clasificador, contador).analizar(c.consulta):
                if ev.tipo == "resultado":
                    resultado = ev.datos["resultado"]
                elif ev.tipo == "error":
                    errores.append(ev.mensaje)
            fila = {"id": c.id, "variante": nombre, "llamadas": contador.llamadas, "error": "; ".join(errores)}
            if resultado is not None:
                ids = [p.candidato.doc_id for p in resultado.precedentes]
                ids_por_variante[nombre] = ids
                citas = resultado.citas or {}
                fila.update(conceptos=resultado.entidades, precedentes=len(ids),
                            pronostico=bool(_RE_PRONOSTICO.search(resultado.sintesis)),
                            cita_valida=(citas["con_cita_valida"] / citas["afirmaciones"])
                            if citas.get("afirmaciones") else None)
                if c.id in env.juicios:
                    r3 = metricas_graduadas(ids, env.juicios[c.id], k=3)
                    faltan = [d for d in ids[:3] if d not in env.juicios[c.id]]
                    sin_juicio.update((c.id, d) for d in faltan)
                    fila.update(p3=r3["p5"], ndcg3=r3["ndcg5"], mostrados=len(ids[:3]), sin_juicio=len(faltan))
            filas.append(fila)
        log(f"[{i}/{len(consultas)}] {c.id}: mismos precedentes "
            f"{'sí' if len(set(map(tuple, ids_por_variante.values()))) == 1 else 'no'}")
    d = pd.DataFrame(filas)
    nombres = list(variantes)

    def media(v: str, col: str):
        x = d[d["variante"] == v][col].dropna() if col in d else pd.Series(dtype=float)
        return round(float(x.astype(float).mean()), 3) if len(x) else None

    corrida.tabla("La app completa con el LLM local y con el de la versión web",
                  f"Consultas validadas de la partición sin «sin respuesta» ({'todas' if completa else 'muestra estable'}"
                  f"); búsqueda densa {config.BUSQUEDA_DENSA}, media precisión {config.EMBEDDING_MEDIA_PRECISION}; "
                  "mismas fichas precalculadas. P@3 y nDCG@3 solo en consultas con juicios (referencia: "
                  f"{env.fuente_juicios}).", pd.DataFrame([{
                      "variante": v, "consultas": int((d["variante"] == v).sum()),
                      "con resultado": int(d[d["variante"] == v]["precedentes"].notna().sum()) if "precedentes" in d else 0,
                      "P@3": media(v, "p3"), "nDCG@3": media(v, "ndcg3"),
                      "afirmaciones con cita válida": media(v, "cita_valida"),
                      "síntesis con pronóstico": int(d[d["variante"] == v]["pronostico"].fillna(False).sum())
                      if "pronostico" in d else 0,
                      "llamadas al LLM por consulta": media(v, "llamadas"),
                      "precedentes sin juicio": f"{int(d[d['variante'] == v]['sin_juicio'].sum())}/"
                                                f"{int(d[d['variante'] == v]['mostrados'].sum())}" if "sin_juicio" in d else "—",
                      "errores": int((d[d["variante"] == v]["error"] != "").sum())} for v in nombres]))
    # Un precedente sin juicio cuenta como no relevante: si una variante muestra sentencias fuera del agrupamiento
    # con que se armó la referencia, P@3 y nDCG@3 la castigan aunque acierte el delito.
    corrida.extra["pares_sin_juicio"] = sorted(map(list, sin_juicio))
    if sin_juicio:
        corrida.advertir(f"{len(sin_juicio)} pares (consulta, precedente mostrado) sin juicio cuentan como no "
                         "relevantes. Para juzgarlos: `jueces --ampliar-desde <este resultado .json>`, los jueces "
                         "(`jueces --modelo ... --tareas relevancia`), `referencias` y repetir este experimento.")
    fallas = d[d["error"] != ""][["id", "variante", "error"]]
    if len(fallas):
        corrida.tabla("Consultas con error", "Se excluyen de las comparaciones pareadas.",
                      fallas.rename(columns={"id": "consulta"}))
    comparaciones = []
    for col, etiqueta in (("p3", "P@3"), ("ndcg3", "nDCG@3"), ("cita_valida", "afirmaciones con cita válida")):
        if col not in d:
            continue
        pares = d.pivot(index="id", columns="variante", values=col).dropna()
        if len(pares) < 2:
            continue
        dif = m.bootstrap_diferencia_pareada(pares[nombres[1]].astype(float).tolist(),
                                             pares[nombres[0]].astype(float).tolist())
        comparaciones.append({"métrica": etiqueta, "consultas": dif["n"],
                              "diferencia (web − local)": f"{dif['diferencia']:+.3f} [{dif['ic_inf']:+.3f}, "
                                                          f"{dif['ic_sup']:+.3f}]",
                              "significativa": "sí" if dif["significativa"] else "no"})
    corrida.tabla("Comparaciones pareadas", "Mismas consultas; IC 95 % por bootstrap pareado.",
                  pd.DataFrame(comparaciones))
    if "conceptos" in d:
        conc = d.pivot(index="id", columns="variante", values="conceptos").dropna()
        corrida.tabla("Conceptos clave", "Consultas en que ambos LLM extraen exactamente los mismos conceptos, y "
                      "ejemplos de las primeras consultas.", pd.DataFrame(
                          [{"consultas": len(conc), "mismos conceptos": int((conc[nombres[0]] == conc[nombres[1]]).sum())}]))
        corrida.tabla("Ejemplos de conceptos", "Las cinco primeras consultas de la muestra.",
                      conc.head(5).reset_index().rename(columns={"id": "consulta"}), diagnostico=True)
    return corrida


# --------------------------------------------------------------------------------------------------------------
# Perfil del tribunal de alzada
# --------------------------------------------------------------------------------------------------------------


def experimento_perfil_tribunal(env: Entorno, llm, log: Callable[[str], None] = print) -> Corrida:
    """¿Recupera la app igual de bien cuando la consulta la plantea el tribunal de alzada? Cada consulta validada se
    reescribe con el LLM como «Toca en estudio: ...» (mismos hechos, acto y agravios; `PROMPT_CONSULTA_TRIBUNAL`) y
    se mide con la misma referencia que la redacción del abogado: Hit@3 de familia (sin la sentencia fuente) y nDCG@5
    de la lista de la app. Diferencia pareada por consulta con IC 95 % por bootstrap."""
    import dataclasses

    from ..embeddings import embed_texts
    from ..pipeline import limpiar_conceptos

    corrida = env.corrida
    abogado = [p for p in preparar(env) if not p.consulta.sin_respuesta]
    log(f"Reescribiendo {len(abogado)} consultas como toca en estudio...")
    textos, conceptos = [], []
    for p in abogado:
        t = llm.generate(prompts.PROMPT_CONSULTA_TRIBUNAL.format(consulta=p.consulta.consulta)).strip().strip('"')
        textos.append(t)
        conceptos.append(limpiar_conceptos(llm.generate(prompts.prompt_conceptos().format(texto_consulta=t)), t)[0])
    tribunal = [Preparada(dataclasses.replace(p.consulta, consulta=t), q, k, f"{t} {k}")
                for p, t, q, k in zip(abogado, textos, embed_texts(textos, kind="query"), conceptos)]

    def medir(p: Preparada) -> dict:
        c = p.consulta
        sin = {c.doc_id_fuente} if c.documento_conocido else None
        fila = {}
        if c.documento_conocido:
            _, _, rk = _clasificacion(env, p, excluir=sin)
            fila["hit3_familia"] = resumen_categorias(c.tipo, c.familia, rk, env.clasificador.tipos_de,
                                                      env.familias)["hit3_familia"]
        if c.id in env.juicios:
            amplios = env.store.buscar(c.consulta, query_embedding=p.q, consulta_lexica=p.lexica)
            _, _, rk = _clasificacion(env, p, excluir=sin)
            ids = _lista_pipeline(env, p, rk, amplios, config.NUM_CATEGORIAS_FILTRO, None)
            fila["ndcg5"] = metricas_graduadas(ids, env.juicios[c.id])["ndcg5"]
        return fila

    filas = [(medir(a), medir(t)) for a, t in zip(abogado, tribunal)]
    resumen = []
    for clave, nombre in (("hit3_familia", "Hit@3 de familia"), ("ndcg5", "nDCG@5 contra la referencia")):
        pares = [(a[clave], t[clave]) for a, t in filas if clave in a and clave in t]
        va, vt = [x for x, _ in pares], [y for _, y in pares]
        dif = m.bootstrap_diferencia_pareada(vt, va)
        resumen.append({"métrica": nombre, "consultas": dif["n"], "abogado": round(float(np.mean(va)), 3),
                        "tribunal de alzada": round(float(np.mean(vt)), 3),
                        "diferencia (tribunal − abogado)": f"{dif['diferencia']:+.3f} [{dif['ic_inf']:+.3f}, "
                                                           f"{dif['ic_sup']:+.3f}]",
                        "significativa": "sí" if dif["significativa"] else "no"})
    corrida.tabla("Perfil del tribunal de alzada frente al del abogado",
                  "Mismas consultas validadas, reescritas por el LLM como toca en estudio; misma referencia "
                  "automática. Hit@3 de familia sin la sentencia fuente (leave-one-out); nDCG@5 de la lista de la app "
                  "(filtro top-3, RRF k=60). Diferencia pareada con IC 95 % por bootstrap.", pd.DataFrame(resumen))
    corrida.tabla("Ejemplos de reescritura", "Las tres primeras consultas, en ambas redacciones.", pd.DataFrame(
        [{"id": a.consulta.id, "abogado": a.consulta.consulta, "tribunal de alzada": t.consulta.consulta}
         for a, t in zip(abogado[:3], tribunal[:3])]), diagnostico=True)
    corrida.parametros["prompt"] = "PROMPT_CONSULTA_TRIBUNAL"
    return corrida


# --------------------------------------------------------------------------------------------------------------
# Controles de calidad (LLM)
# --------------------------------------------------------------------------------------------------------------


def resumen_binario(humano: list[bool], sistema: list[bool | None]) -> dict:
    """Matriz de confusión de un control (positivo = deja pasar) contra el humano. Los veredictos no
    interpretables (None) cuentan como SI, porque así se comporta la app (falla abierta), y se reportan aparte."""
    s = [True if v is None else v for v in sistema]
    vp = sum(h and x for h, x in zip(humano, s))
    fp = sum((not h) and x for h, x in zip(humano, s))
    fn = sum(h and not x for h, x in zip(humano, s))
    vn = sum((not h) and not x for h, x in zip(humano, s))
    r = m.precision_recall_f1_binario(vp, fp, fn, vn)
    r.update(VP=vp, FP=fp, FN=fn, VN=vn, no_interpretables=sum(v is None for v in sistema))
    r["tasa_no_interpretables"] = r["no_interpretables"] / len(sistema) if sistema else 0.0
    return r


def _filas_qc(nombre: str, r: dict, recall_aciertos: int, n_relevantes: int) -> dict:
    lo, hi = m.wilson_ic(recall_aciertos, n_relevantes)
    return {"variante": nombre, "n": r["n"], "VP": r["VP"], "FP": r["FP"], "FN": r["FN"], "VN": r["VN"],
            "precisión": r["precision"], "recall": r["recall"], "recall IC95": f"[{lo:.3f}, {hi:.3f}]",
            "especificidad": r["especificidad"], "F1": r["f1"], "kappa": r["kappa"],
            "no interpretables": r["tasa_no_interpretables"]}


def experimento_qc(env: Entorno, llm, variantes: Iterable[str] = ("inicio", "fragmento_similar"),
                   log: Callable[[str], None] = print) -> Corrida:
    """QC_1 sobre los pares con referencia (relevante = relevancia ≥ 1). QC_2 es determinista y no se mide aquí:
    lo que decide (la familia del delito de la ficha) lo mide `fichas-referencia`.

    Variantes del texto que lee QC_1: "inicio" (primeros caracteres), "fragmento_similar" (el de la app) y "ficha"
    (campos de la ficha precalculada: delito, acto impugnado, agravios...; sin ficha, el fragmento similar). Con
    sufijo ":vNN" la variante usa esa versión del prompt (p. ej. "ficha:v12"); sin sufijo, la de la app. Con
    "@modelo", otro modelo de Ollama (p. ej. "fragmento_similar@qwen2.5:7b"). Con dos o más variantes, la primera se
    compara por pares con las demás en recall y especificidad. Tiempo: mediana por llamada sin caché y primera
    llamada (incluye la carga del modelo cuando la variante anterior usó otro)."""
    import dataclasses
    import statistics

    from ..llm import get_client
    from ..embeddings import embed_query
    from ..fichas import FichaPenal
    from ..fichas_precalculadas import cargar
    from ..pipeline import parse_veredicto

    corrida = env.corrida
    consultas = {c.id: c for c in env.consultas}
    pares = [(cid, d, rel) for cid, docs in env.juicios.items() if cid in consultas for d, rel in docs.items()
             if d in env.store.corpus.index]
    corrida.parametros.update(variantes=list(variantes), prompt_qc1=config.PROMPT_QC1_VERSION)
    if not pares:
        corrida.advertir("No hay pares con referencia (`referencias`) para las consultas de esta partición: QC_1 por medir.")
    else:
        embs: dict[str, np.ndarray] = {}
        filas, detalle, por_variante, sin_ficha = [], [], {}, 0
        humano = [rel >= 1 for _, _, rel in pares]
        fichas = {}
        if any(v.split(":")[0] == "ficha" for v in variantes):
            t = cargar()
            fichas = dict(zip(t.loc[t["json_valido"].astype(bool), "doc_id"], t.loc[t["json_valido"].astype(bool), "ficha"]))
        tiempos, clientes = {}, {}
        for variante in variantes:
            log(f"QC_1 ({variante}) sobre {len(pares)} pares...")
            spec, _, modelo = variante.partition("@")
            contexto, _, version = spec.partition(":")
            plantilla = prompts.prompt_qc1(version or None)  # sin sufijo, el mismo prompt que la app
            cliente = llm if not modelo else clientes.setdefault(modelo, LLMConCache(get_client(
                dataclasses.replace(llm.settings, model=modelo))))
            sistema, tiempos[variante] = [], []
            for i, (cid, doc_id, _) in enumerate(pares, 1):
                consulta = consultas[cid].consulta
                if contexto == "ficha" and doc_id in fichas:
                    fragmento = FichaPenal.desde_guardada(fichas[doc_id]).campos_markdown()[:config.QC1_MAX_CHARS]
                elif contexto in ("fragmento_similar", "ficha"):
                    sin_ficha += contexto == "ficha"
                    q = embs.setdefault(cid, embed_query(consulta))
                    fragmento = env.store.fragmento_mas_similar(doc_id, q)
                else:
                    fragmento = env.store.corpus.loc[doc_id, "texto"][:2500]
                aciertos, t0 = getattr(cliente, "aciertos", 0), time.perf_counter()
                resp = cliente.generate(plantilla.format(texto_consulta=consulta, fragmento_documento=fragmento))
                if getattr(cliente, "aciertos", 0) == aciertos:  # llamada real, no de la caché
                    tiempos[variante].append(time.perf_counter() - t0)
                sistema.append(parse_veredicto(resp))
                if i % 25 == 0:
                    log(f"   {i}/{len(pares)}")
            r = resumen_binario(humano, sistema)
            por_variante[variante] = [v is not False for v in sistema]  # no interpretable = SI, como la app
            t = tiempos[variante]
            filas.append({**_filas_qc(f"QC_1 · {variante}", r, r["VP"], r["VP"] + r["FN"]),
                          "llamadas sin caché": len(t),
                          "s por llamada (mediana)": round(statistics.median(t[1:] or t), 2) if t else float("nan"),
                          "primera llamada (s)": round(t[0], 2) if t else float("nan")})
            detalle += [{"variante": variante, "consulta": cid, "doc_id": d, "relevancia": rel,
                         "veredicto": "—" if v is None else ("SI" if v else "NO")}
                        for (cid, d, rel), v in zip(pares, sistema)]
        corrida.tabla(
            "QC_1 (relevancia) contra la referencia",
            f"Referencia: {env.fuente_juicios}. Positivo = QC_1 deja pasar el documento. Recall = fracción de documentos relevantes que conserva (lo que "
            "falta son descartes injustos; es el criterio principal, porque un precedente descartado no llega al usuario). Los veredictos no "
            "interpretables cuentan como SI (así se comporta la app) y su tasa se reporta aparte.",
            pd.DataFrame(filas))
        if len(variantes) > 1:
            base, comparadas = list(variantes)[0], []
            for otra in list(variantes)[1:]:
                for medida, grupo in (("recall (pares relevantes)", True), ("especificidad (pares no relevantes)", False)):
                    idx = [i for i, h in enumerate(humano) if h == grupo]
                    a = [float(por_variante[base][i] == grupo) for i in idx]
                    b = [float(por_variante[otra][i] == grupo) for i in idx]
                    dif = m.bootstrap_diferencia_pareada(b, a)
                    comparadas.append({"comparación": f"{otra} − {base}", "medida": medida, "pares": dif["n"],
                                       base: round(float(np.mean(a)), 3), otra: round(float(np.mean(b)), 3),
                                       "diferencia": f"{dif['diferencia']:+.3f} [{dif['ic_inf']:+.3f}, {dif['ic_sup']:+.3f}]",
                                       "significativa": "sí" if dif["significativa"] else "no"})
            corrida.tabla("Comparación por pares de las variantes",
                          "Mismos pares (consulta, sentencia). Diferencia pareada con IC 95 % por bootstrap; una "
                          "variante solo mejora si sube la especificidad sin bajar el recall de forma significativa."
                          + (f" {sin_ficha} lecturas sin ficha precalculada usan el fragmento similar."
                             if fichas else ""),
                          pd.DataFrame(comparadas))
        corrida.tabla("Veredictos de QC_1 por par", "Lo usa el comando `errores` (descartes de pares relevantes).",
                      pd.DataFrame(detalle), diagnostico=True)
    return corrida


def experimento_qc_diagnostico(store, clasificador, llm, k: int = 5, log: Callable[[str], None] = print) -> Corrida:
    """Diagnóstico de QC_1 SIN anotaciones: con los 16 ejemplos penales de la app, qué fracción de sus k primeros
    candidatos descarta cada versión del prompt y cada contexto, y en cuántas consultas descarta todo.

    No mide calidad (no sabemos cuáles descartes son correctos): solo muestra qué tan estricto es el control.
    La calidad se mide con `qc` contra juicios humanos."""
    from ..embeddings import embed_query
    from ..pipeline import buscar_candidatos, parse_veredicto
    from .regresion import EJEMPLOS_PENALES, conceptos_para, leer_conceptos

    cache = leer_conceptos()
    pares = []
    for e in EJEMPLOS_PENALES:
        q = embed_query(e.texto)
        b = buscar_candidatos(store, clasificador, e.texto, conceptos_para(e.texto, "v11", cache), q,
                              config.RAG_NUM_RESULTS_DESIRED)
        pares += [(e, q, c) for c, _ in b.candidatos[:k]]
    filas, detalle = [], []
    for version in ("v10", "v11"):
        for contexto in ("inicio", "fragmento_similar"):
            log(f"   QC_1 {version} · {contexto} ({len(pares)} pares)...")
            veredictos: dict[str, list] = {}
            app = version == config.PROMPT_QC1_VERSION and contexto == config.QC1_CONTEXTO
            for e, q, c in pares:
                frag = (store.fragmento_mas_similar(c.doc_id, q, config.QC1_MAX_CHARS) if contexto == "fragmento_similar"
                        else c.texto[:config.QC1_MAX_CHARS])
                resp = llm.generate(prompts.prompt_qc1(version).format(texto_consulta=e.texto, fragmento_documento=frag))
                veredictos.setdefault(e.etiqueta, []).append(parse_veredicto(resp))
                if app:  # para `errores`: qué candidato descartó la configuración de la app
                    v = veredictos[e.etiqueta][-1]
                    detalle.append({"ejemplo": e.etiqueta, "posición": len(veredictos[e.etiqueta]),
                                    "doc_id": c.doc_id, "tipo": c.tipo,
                                    "veredicto": "—" if v is None else ("SI" if v else "NO")})
            todos = [v for vs in veredictos.values() for v in vs]
            filas.append({"prompt QC_1": version, "contexto": contexto, "pares": len(todos),
                          "descartados (NO)": sum(v is False for v in todos) / len(todos),
                          "ambiguos": sum(v is None for v in todos) / len(todos),
                          f"consultas con los {k} descartados": sum(all(v is False for v in vs)
                                                                    for vs in veredictos.values())})
    corrida = Corrida("qc-diagnostico", parametros={"k": k, "consultas": "16 ejemplos penales de la app"})
    corrida.tabla("Tasa de descarte de QC_1 por versión y contexto",
                  f"Para los {k} primeros candidatos de cada uno de los 16 ejemplos penales. Solo diagnóstico: un "
                  "descarte puede ser correcto o injusto; la calidad se mide con `qc` contra juicios humanos.",
                  pd.DataFrame(filas), diagnostico=True)
    corrida.tabla("Veredictos de QC_1 por candidato (configuración de la app)",
                  f"Prompt {config.PROMPT_QC1_VERSION} · contexto {config.QC1_CONTEXTO}. Lo usa el comando `errores`.",
                  pd.DataFrame(detalle), diagnostico=True)
    return corrida


# --------------------------------------------------------------------------------------------------------------
# Generación de fichas (LLM)
# --------------------------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------------------------
# Latencia (LLM, sin caché)
# --------------------------------------------------------------------------------------------------------------


def experimento_latencia(env: Entorno, llm_cliente, max_consultas: int = 10,
                         log: Callable[[str], None] = print) -> Corrida:
    """Ejecuta la app completa en N consultas y mide p50/p95 por etapa, llamadas al LLM por consulta,
    descartes por control y veredictos ambiguos."""
    from ..pipeline import PASOS, Copiloto

    corrida = env.corrida
    corrida.parametros["max_consultas"] = max_consultas
    tiempos = {k: [] for k, _ in PASOS}
    totales, llamadas, descartes, ambiguos, fallidas = [], [], Counter(), [], 0
    citas = Counter()
    for i, c in enumerate(env.consultas[:max_consultas], 1):
        llm = LLMContador(llm_cliente)
        cop = Copiloto(env.store, env.clasificador, llm)
        inicio: dict[str, float] = {}
        t0 = time.time()
        resultado = None
        for ev in cop.analizar(c.consulta):
            if ev.tipo == "paso_inicio":
                inicio[ev.paso] = time.time()
            elif ev.tipo == "paso_fin":
                tiempos[ev.paso].append(time.time() - inicio[ev.paso])
            elif ev.tipo == "resultado":
                resultado = ev.datos["resultado"]
        totales.append(time.time() - t0)
        llamadas.append(llm.llamadas)
        if resultado is None:
            fallidas += 1
        else:
            descartes.update(d["motivo"] for d in resultado.descartados)
            ambiguos.append(getattr(resultado, "veredictos_ambiguos", 0))
            citas.update(resultado.citas or {})
            citas["consultas con síntesis verificada"] += resultado.citas is not None
        log(f"   [{i}] {c.id}: {totales[-1]:.0f} s · {llm.llamadas} llamadas")
    filas = []
    for k, nombre in PASOS:
        if tiempos[k]:
            filas.append({"etapa": nombre, "n": len(tiempos[k]), **m.percentiles(tiempos[k])})
    filas.append({"etapa": "Total por consulta", "n": len(totales), **m.percentiles(totales)})
    corrida.tabla("Latencia (segundos)", "p50 = experiencia típica; p95 = la peor razonable.", pd.DataFrame(filas))
    corrida.tabla("Llamadas al LLM y descartes", "Por consulta ejecutada.", pd.DataFrame([{
        "consultas": len(totales), "sin resultado": fallidas,
        **{f"llamadas {k}": v for k, v in m.percentiles(llamadas).items()},
        "llamadas promedio": float(np.mean(llamadas)) if llamadas else 0.0,
        **{f"descartes {k}": v / max(1, len(totales)) for k, v in descartes.items()},
        "veredictos ambiguos por consulta": float(np.mean(ambiguos)) if ambiguos else 0.0}]))
    if citas["afirmaciones"]:
        n = citas["afirmaciones"]
        corrida.tabla("Citas de la síntesis (diagnóstico)",
                      "Afirmaciones = frases de 30+ caracteres de la síntesis del LLM (sin la lista a favor / en contra, "
                      "que arma el código). Cita válida = cita un precedente existente y, si menciona un sentido del "
                      "fallo o un delito, coincide con la ficha citada. Sin anotación: no dice si la afirmación es "
                      "verdadera, solo si es verificable.", pd.DataFrame([{
                          "consultas": citas["consultas con síntesis verificada"], "afirmaciones": n,
                          "con cita válida": f"{citas['con_cita_valida']} ({citas['con_cita_valida'] / n:.1%})",
                          "sin cita": f"{citas['sin_cita']} ({citas['sin_cita'] / n:.1%})",
                          "marcadas verificar": f"{citas['marcadas']} ({citas['marcadas'] / n:.1%})"}]),
                      diagnostico=True)
    import torch

    if torch.cuda.is_available():
        corrida.extra["gpu"] = torch.cuda.get_device_name(0)
        corrida.extra["vram_pico_embeddings_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return corrida



# --------------------------------------------------------------------------------------------------------------
# Diagnóstico de las fichas precalculadas (sin anotación)
# --------------------------------------------------------------------------------------------------------------


CAMPOS_TEXTO_FICHA = ["tribunal", "fecha_resolucion", "identificador", "etapa_procesal", "acto_impugnado", "apelante",
                      "delitos", "hechos_clave", "decision", "resumen"]
CAMPOS_LISTA_FICHA = ["agravios", "fundamento_legal", "pruebas_decisivas"]


def indicadores_fichas(t: pd.DataFrame) -> dict:
    """Conteos sin anotación de una tabla de fichas (formato de `fichas_precalculadas`): JSON válido, reintentos,
    sentido LLM vs. reglas, artículos no encontrados y "dato no disponible" (campos de texto y listas vacías)."""
    from ..fichas import DATO_NO_DISPONIBLE, FichaPenal, extraer_articulos

    validas = t[t["json_valido"].astype(bool)]
    fichas = [FichaPenal.desde_guardada(j) for j in validas["ficha"]]
    ambos = validas.dropna(subset=["sentido_llm", "sentido_reglas"])
    faltan = [len(json.loads(a)) for a in validas["articulos_no_encontrados"]]
    vacios = {c: sum(getattr(f, c) == DATO_NO_DISPONIBLE for f in fichas) for c in CAMPOS_TEXTO_FICHA}
    vacios.update({c: sum(not getattr(f, c) for f in fichas) for c in CAMPOS_LISTA_FICHA})
    return {"n": len(t), "validas": len(validas), "reintento": int((validas["intentos"] > 1).sum()),
            "con_reglas": int(validas["sentido_reglas"].notna().sum()), "ambos": len(ambos),
            "coinciden": int((ambos["sentido_llm"] == ambos["sentido_reglas"]).sum()),
            "fichas_con_faltan": sum(f > 0 for f in faltan), "faltan": sum(faltan),
            "citados": sum(len(extraer_articulos(f.campos_markdown())) for f in fichas),
            "vacios_por_campo": vacios, "vacios": sum(vacios.values()),
            "campos": len(fichas) * len(vacios), "sentido_otro": sum(f.sentido_fallo == "OTRO" for f in fichas),
            "segundos": t["segundos"].tolist(), "cruce": ambos[["sentido_llm", "sentido_reglas"]], "fichas": fichas}


def diagnostico_fichas(tabla: pd.DataFrame, version: str) -> Corrida:
    """Qué tan confiables parecen las fichas precalculadas, SIN anotación humana: concordancia del sentido del
    fallo entre el LLM y los resolutivos (reglas), artículos citados que no aparecen en la sentencia, JSON inválido
    tras el reintento y "dato no disponible" por campo. No mide exactitud: dice dónde mirar primero al anotar."""
    corrida = Corrida("fichas-diagnostico", parametros={"version_ficha": version})
    t = tabla[tabla["version"] == version]
    i = indicadores_fichas(t)
    n, ambos, fichas = i["n"], i["cruce"], i["fichas"]
    p = lambda k, d: f"{k}/{d} ({k / d:.1%})" if d else "—"  # noqa: E731
    corrida.tabla("Resumen", "Diagnóstico sin anotación: un desacuerdo o un artículo ausente no es necesariamente un "
                  "error del LLM (las reglas también fallan y hay sentencias con páginas omitidas).", pd.DataFrame([
                      {"indicador": "Fichas de esta versión", "valor": str(n)},
                      {"indicador": "JSON inválido tras el reintento", "valor": p(n - i["validas"], n)},
                      {"indicador": "Necesitaron reintento (y quedaron válidas)", "valor": p(i["reintento"], i["validas"])},
                      {"indicador": "Sentido leído por reglas (cobertura)", "valor": p(i["con_reglas"], i["validas"])},
                      {"indicador": "Sentido LLM = reglas (donde hay ambos)", "valor": p(i["coinciden"], i["ambos"])},
                      {"indicador": "Fichas con algún artículo no encontrado en la sentencia",
                       "valor": p(i["fichas_con_faltan"], i["validas"])},
                      {"indicador": "Artículos citados no encontrados en la sentencia",
                       "valor": p(i["faltan"], i["citados"])},
                      {"indicador": "Segundos por ficha (p50 / p95)",
                       "valor": " / ".join(f"{v:.0f}" for v in m.percentiles(t["segundos"].tolist()).values()) if n else "—"},
                  ]), diagnostico=True)
    if len(ambos):
        cruce = pd.crosstab(ambos["sentido_llm"], ambos["sentido_reglas"]).reset_index()
        corrida.tabla("Sentido del fallo: LLM (filas) vs. resolutivos por reglas (columnas)",
                      "La diagonal son coincidencias.", cruce.rename(columns={"sentido_llm": "LLM \\ reglas"}),
                      diagnostico=True)
    filas = [{"campo": c, "dato no disponible": p(v, len(fichas))} for c, v in i["vacios_por_campo"].items()]
    filas.append({"campo": "sentido_fallo = OTRO", "dato no disponible": p(i["sentido_otro"], len(fichas))})
    corrida.tabla("Dato no disponible por campo", "Listas: vacías. Un campo muy vacío es el primero a revisar al "
                  "anotar (o el texto lo testó).", pd.DataFrame(filas), diagnostico=True)
    corrida.extra["n_fichas"] = n
    return corrida
