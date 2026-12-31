"""Preguntas sobre los precedentes mostrados (config.PREGUNTAS; activas solo en modo público).

El usuario pregunta sobre el texto completo de las sentencias que la app le mostró. De cada una se toman los
fragmentos del índice más parecidos a la pregunta (`PREGUNTAS_PASAJES_POR_PRECEDENTE`) y el modelo responde solo con
ellos: cada afirmación cita su precedente ([P1]) y un pasaje textual entre comillas latinas. El código comprueba que
cada pasaje citado aparezca literalmente en la sentencia citada; si no, la afirmación se marca «verificar». Si los
pasajes no responden la pregunta, el modelo debe contestar NO_CONSTA.

Las respuestas se guardan para no volver a gastar cuota. La clave junta la pregunta normalizada, las sentencias (y la
huella de su texto), el modelo con sus parámetros, el prompt y el código de este módulo: si cualquiera cambia, la
respuesta se vuelve a generar. Se leen de `data/demo/respuestas/` (las de los ejemplos, en el repositorio) y de
`data/cache/respuestas/`; en esta última solo se escriben las de las preguntas sugeridas, que no traen datos del
usuario. Las preguntas redactadas por el usuario se conservan solo durante su sesión.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config

NO_CONSTA = "No consta en los precedentes mostrados."
SUGERIDAS = (
    "¿Qué razones expuso la Sala para calificar los agravios?",
    "¿Qué valor otorgó la Sala a las pruebas en que sustentó su decisión?",
    "¿Qué preceptos legales y criterios jurisprudenciales invocó la Sala?",
)
DIR_EJEMPLOS = config.DATA_DIR / "demo" / "respuestas"
DIR_CACHE = config.DATA_DIR / "cache" / "respuestas"

PROMPT = """Eres un abogado penalista. Responde la PREGUNTA con base ÚNICA Y EXCLUSIVAMENTE en los PASAJES transcritos
abajo, tomados de las sentencias de los precedentes que se muestran al usuario.

Reglas:
- Escribe de 1 a 4 viñetas. Cada viñeta afirma algo de un solo precedente y termina con su número entre corchetes,
  [P1], seguido de una cita textual breve (de 10 a 40 palabras) copiada literalmente de ese pasaje, entre comillas
  latinas: «...».
- No afirmes nada que los pasajes no digan ni uses conocimiento externo.
- Si los pasajes no responden la pregunta, escribe únicamente: """ + NO_CONSTA + """
- No pronostiques el resultado de ningún caso ni formules recomendaciones.
- Redacción jurídica formal, en español.

PREGUNTA:
{pregunta}

PASAJES:
{pasajes}
"""

_RE_CITA = re.compile(r"«([^»]+)»")
_RE_NUMERO = re.compile(r"\[\s*P\s?(\d+)\s*\]", re.IGNORECASE)
_PALABRAS_MINIMAS = 5  # una cita más corta ("la Sala", "infundado") no comprueba nada


@dataclass
class Respuesta:
    pregunta: str
    texto: str                 # respuesta del modelo con las marcas «verificar» del código
    no_consta: bool
    afirmaciones: int = 0      # viñetas o líneas con contenido
    verificadas: int = 0       # con al menos una cita localizada literalmente en el precedente citado
    modelo: str = ""
    pasajes: list[dict] = field(default_factory=list)  # {"numero", "documento", "texto"} que leyó el modelo

    def markdown(self) -> str:
        return f"**{self.pregunta}**\n\n{self.texto}\n"


def normalizar_pregunta(pregunta: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", pregunta)).strip().lower()


def _plano(texto: str) -> str:
    """Minúsculas, sin acentos ni signos: así una cita con otra puntuación o salto de línea se sigue localizando."""
    t = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def es_no_consta(texto: str) -> bool:
    return _plano(texto).startswith(_plano(NO_CONSTA)[:len("no consta")])


def pasajes(store, precedentes: list[tuple[int, str]], pregunta: str,
            por_precedente: int | None = None) -> list[dict]:
    """Los fragmentos del índice de cada precedente más parecidos a la pregunta y, con
    config.PREGUNTAS_RESOLUTIVOS, el último (los puntos resolutivos), en el orden del texto."""
    from .embeddings import chunks_de, embed_query

    k = por_precedente or config.PREGUNTAS_PASAJES_POR_PRECEDENTE
    q = embed_query(pregunta).astype(np.float32)
    salida = []
    for numero, doc_id in precedentes:
        texto = store.corpus.loc[doc_id, "texto"]
        filas = np.flatnonzero(store.chunk_doc == doc_id)
        if not len(filas):
            continue
        fragmentos = chunks_de(texto, store.corpus.loc[doc_id, "materia"],
                               store.manifest.get("max_chunks_penal", store.manifest.get("max_chunks_per_doc", 12)),
                               store.manifest.get("max_chunks_per_doc", 12))
        sims = store.emb[filas].astype(np.float32) @ q
        elegidos = {int(i) for i in np.argsort(-sims)[:k] if i < len(fragmentos)}
        if config.PREGUNTAS_RESOLUTIVOS:
            elegidos.add(len(fragmentos) - 1)
        elegidos = sorted(elegidos)
        salida.append({"numero": numero, "documento": doc_id,
                       "texto": "\n[...]\n".join(fragmentos[i] for i in elegidos)})
    return salida


def _localizada(cita: str, plano: str) -> bool:
    """La cita aparece literalmente; si trae puntos suspensivos, cada tramo de 5 o más palabras debe aparecer."""
    tramos = [_plano(t) for t in re.split(r"\.\.\.|…|\[\.\.\.\]", cita)]
    tramos = [t for t in tramos if t]
    return bool(tramos) and all(t in plano for t in tramos if len(t.split()) >= _PALABRAS_MINIMAS) \
        and any(len(t.split()) >= _PALABRAS_MINIMAS for t in tramos)


def verificar(respuesta: str, textos: dict[int, str]) -> tuple[str, int, int]:
    """Marca cada afirmación cuyo pasaje citado no aparece literalmente en la sentencia del precedente que cita.
    Devuelve (texto marcado, afirmaciones, verificadas). `textos`: número del precedente -> texto completo."""
    planos = {n: _plano(t) for n, t in textos.items()}
    lineas, afirmaciones, verificadas = [], 0, 0
    for linea in respuesta.splitlines():
        contenido = linea.strip(" -*•\t")
        if len(contenido) < 20 or contenido.startswith("#"):
            lineas.append(linea)
            continue
        afirmaciones += 1
        numeros = [int(n) for n in _RE_NUMERO.findall(linea)]
        citas = [c for c in _RE_CITA.findall(linea) if len(_plano(c).split()) >= _PALABRAS_MINIMAS]
        if not numeros:
            problema = "no cita ningún precedente"
        elif any(n not in planos for n in numeros):
            problema = "cita un precedente que no se muestra"
        elif not citas:
            problema = "sin pasaje textual"
        elif not all(any(_localizada(c, planos[n]) for n in numeros) for c in citas):
            problema = "el pasaje citado no se localizó en la sentencia"
        else:
            verificadas += 1
            lineas.append(linea)
            continue
        lineas.append(linea.rstrip() + f" _(verificar: {problema})_")
    return "\n".join(lineas), afirmaciones, verificadas


def _huella_modulo() -> str:
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:16]


def clave(pregunta: str, precedentes: list[tuple[int, str]], textos: dict[int, str],
          settings: config.LLMSettings) -> str:
    partes = {"pregunta": normalizar_pregunta(pregunta),
              "precedentes": [[n, d, hashlib.sha256(textos[n].encode()).hexdigest()[:16]] for n, d in precedentes],
              "llm": [settings.provider, settings.model, settings.temperature, settings.max_tokens, settings.seed,
                      settings.extra_json],
              "pasajes": config.PREGUNTAS_PASAJES_POR_PRECEDENTE, "codigo": _huella_modulo()}
    return hashlib.sha256(json.dumps(partes, sort_keys=True).encode()).hexdigest()[:24]


def buscar_guardada(k: str, directorios: tuple[Path, ...] = (DIR_EJEMPLOS, DIR_CACHE)) -> Respuesta | None:
    for d in directorios:
        try:
            return Respuesta(**json.loads((d / f"{k}.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            continue
    return None


def guardar(k: str, r: Respuesta, directorio: Path = DIR_CACHE) -> Path | None:
    try:
        directorio.mkdir(parents=True, exist_ok=True)
        p = directorio / f"{k}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(r), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)
        return p
    except OSError:  # sin permiso de escritura: la respuesta se muestra igual
        return None


def responder(llm, store, precedentes: list[tuple[int, str]], pregunta: str) -> Respuesta:
    """Una llamada al modelo con los pasajes de cada precedente; la respuesta, verificada por reglas."""
    ps = pasajes(store, precedentes, pregunta)
    bloques = "\n\n---\n\n".join(f"[P{p['numero']}] ({p['documento']}):\n{p['texto']}" for p in ps)
    salida = llm.generate(PROMPT.format(pregunta=pregunta.strip(), pasajes=bloques)).strip()
    if es_no_consta(salida) or not salida:
        return Respuesta(pregunta.strip(), NO_CONSTA, True, modelo=llm.settings.model, pasajes=ps)
    textos = {n: store.corpus.loc[d, "texto"] for n, d in precedentes}
    marcado, afirmaciones, verificadas = verificar(salida, textos)
    return Respuesta(pregunta.strip(), marcado, False, afirmaciones, verificadas, llm.settings.model, ps)


def responder_guardando(llm, store, precedentes: list[tuple[int, str]], pregunta: str,
                        persistir: bool) -> tuple[Respuesta, bool]:
    """(respuesta, guardada): la guardada si existe; si no, la genera y, con `persistir`, la guarda en disco."""
    textos = {n: store.corpus.loc[d, "texto"] for n, d in precedentes}
    k = clave(pregunta, precedentes, textos, llm.settings)
    r = buscar_guardada(k)
    if r is not None:
        return r, True
    r = responder(llm, store, precedentes, pregunta)
    if persistir:
        guardar(k, r)
    return r, False
