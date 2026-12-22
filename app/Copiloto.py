"""Co-piloto Jurídico — interfaz web (Streamlit). Rama web: versión en línea gratuita (Streamlit Community Cloud).

Los ejemplos se muestran ya analizados con la misma configuración (data/demo/, `python app/exportar_demo.py`); una
descripción propia se analiza con el modelo de lenguaje remoto (Cloudflare Workers AI). La configuración está en
app/arranque.py.

Ejecutar desde la raíz del repositorio:
    streamlit run app/Copiloto.py
"""

from __future__ import annotations

import html
import json
import pickle
import random
import re
import time
from datetime import datetime

import streamlit as st

import arranque  # noqa: F401  (ruta de src/ y configuración de la versión web, antes de importar copiloto_juridico)
from copiloto_juridico import cache_resultados, config
from copiloto_juridico.ayudas import AYUDA, AVISO_LEGAL
from copiloto_juridico.ejemplos import EJEMPLOS, PERFILES, ejemplos_de
from copiloto_juridico.fichas import extraer_articulos
from copiloto_juridico.llm import get_client
from copiloto_juridico.evaluacion.familias import etiqueta_familia
from copiloto_juridico.pipeline import PASOS, Copiloto, Opciones, Resultado, familias_disponibles, sugerir_familias

st.set_page_config(page_title="Co-piloto Jurídico", page_icon="⚖️", layout="wide")

from ui_common import (DESCARGA_PDF, OPCIONES_POR_OMISION, PORTAL_STJ, REPOSITORIO, get_clasificador,  # noqa: E402
                       get_store, inject_css, sidebar_configuracion, zip_de_pdf)

DEMO_DIR = arranque.RAIZ / "data" / "demo"

inject_css()
settings, opciones = sidebar_configuracion()
if config.MODO_PUBLICO:
    st.sidebar.info(
        "**Versión en línea de acceso gratuito.** Los análisis se realizan con el modelo Gemma 4 en Cloudflare "
        "Workers AI; los ejemplos se presentan ya analizados con la misma configuración. El texto de una descripción "
        "propia se transmite a Cloudflare, que declara no utilizarlo para entrenar modelos ni conservarlo. **Se "
        "recomienda no incluir nombres ni datos personales.** Dado que la cuota gratuita del modelo es compartida, "
        f"cada sesión admite {config.CONSULTAS_POR_SESION} análisis. La aplicación completa, que ejecuta el modelo "
        f"`llama3.1:8b` en el propio equipo, se encuentra en el [repositorio]({REPOSITORIO}).")
store = get_store()
clasificador = get_clasificador()

st.title("⚖️ Co-piloto Jurídico")
st.markdown("Recuperación y análisis de precedentes de las Salas Penales del Supremo Tribunal de Justicia del Estado "
            "de Jalisco en el recurso de apelación, para dos perfiles de usuario: el abogado (defensor o asesor "
            "jurídico de la víctima) y el tribunal de alzada. El sistema localiza las "
            "resoluciones más afines a la descripción del caso y elabora una ficha de cada una. La **Guía jurídica** "
            "expone el uso del sistema y la interpretación de sus resultados; la **Documentación técnica**, su "
            "arquitectura y su evaluación.")

# --- Consulta ---
ESCRIBIR = "Redactar una consulta propia"
# Por perfil de usuario: contenido esperado de la descripción y advertencia sobre el alcance de los resultados.
NOMBRAR_ACTO = ("Indique la resolución que se apela (auto de vinculación a proceso, prisión preventiva, sentencia "
                "definitiva, etc.): con ese dato, la búsqueda antepone los precedentes del mismo delito y la misma "
                "resolución impugnada.")
GUIA = {
    "abogado": ("Hechos, delito, resolución que se apela y motivos de inconformidad...", NOMBRAR_ACTO),
    "tribunal": ("Toca en estudio: hechos, acto impugnado, apelante y agravios...",
                 NOMBRAR_ACTO + " Los resultados permiten contrastar el criterio de las Salas en supuestos semejantes; "
                 "el sentido de la resolución corresponde exclusivamente a la Sala."),
}


def _cambiar_perfil() -> None:
    st.session_state.update(ejemplo=ESCRIBIR, consulta="")
    st.session_state.pop("resultado", None)


perfil = st.radio("Perfil de usuario", list(PERFILES), format_func=PERFILES.get, key="perfil", horizontal=True,
                  on_change=_cambiar_perfil)
por_etiqueta = {e.etiqueta: e for e in ejemplos_de(perfil)}


def _cargar_ejemplo() -> None:
    ej = por_etiqueta.get(st.session_state["ejemplo"])
    st.session_state["consulta"] = ej.texto if ej else ""


def _otro_ejemplo() -> None:
    st.session_state["ejemplo"] = random.choice([k for k in por_etiqueta if k != st.session_state.get("ejemplo")])
    _cargar_ejemplo()


if "consulta" not in st.session_state:
    st.session_state["consulta"] = ""
col_ej, col_otro = st.columns([5, 1], vertical_alignment="bottom")
col_ej.selectbox("Ejemplo (opcional)", [ESCRIBIR, *por_etiqueta], key="ejemplo", on_change=_cargar_ejemplo)
col_otro.button("Otro ejemplo", on_click=_otro_ejemplo, width="stretch",
                help="Carga al azar otro ejemplo del perfil de usuario elegido")
consulta = st.text_area("Descripción del caso", key="consulta", height=140, placeholder=GUIA[perfil][0])
if GUIA[perfil][1]:
    st.caption(GUIA[perfil][1])


@st.cache_data(show_spinner=False)
def _familias(huella: int) -> dict[str, int]:
    f = familias_disponibles(store.corpus)
    return dict(sorted(f.items(), key=lambda kv: (kv[0] == "otros", kv[0])))  # "otros" al final


@st.cache_data(show_spinner=False, max_entries=200)
def _sugerencia(texto: str, huella: int) -> list[str]:
    return sugerir_familias(store, clasificador, texto)


familias = _familias(len(store.corpus))
sugerencia = [f for f in _sugerencia(consulta.strip(), len(store.corpus)) if f in familias] if consulta.strip() else []
if sugerencia:
    a, b = st.columns([4, 1], vertical_alignment="center")
    a.caption("Sugerencia inicial del sistema conforme a la descripción: "
              + ", ".join(f"**{etiqueta_familia(f)}** ({familias[f]})" for f in sugerencia)
              + ". Es una orientación: puede aceptarse, modificarse o dejar el delito sin seleccionar.")
    b.button("Usar la sugerencia", on_click=lambda: st.session_state.update(familias=sugerencia))
elegidas = st.multiselect("Delito (opcional): uno o varios", list(familias), key="familias",
                          format_func=lambda f: f"{etiqueta_familia(f)} ({familias[f]})",
                          placeholder="Sin selección: el sistema lo deduce de la descripción", help=AYUDA["delito"])
opciones["familias"] = tuple(elegidas)
buscar = st.button("Buscar precedentes", type="primary", disabled=not consulta.strip())


# --- Ejecución: solo los 5 pasos con su estado ---
def render_pasos(estado: dict) -> str:
    filas = []
    for clave, titulo in PASOS:
        e = estado[clave]
        tiempo = f"<span class='time'>{e['t']:.0f} s</span>" if e.get("t") is not None else ""
        detalle = f"<div class='detail'>{html.escape(e['detalle'])}</div>" if e.get("detalle") else ""
        filas.append(f"<div class='cj-step {e['estado']}'><span class='dot'></span>"
                     f"<div class='title'>{titulo}{tiempo}</div>{detalle}</div>")
    return "<div class='cj-steps'>" + "".join(filas) + "</div>"


def ejecutar(texto: str) -> None:
    copiloto = Copiloto(store, clasificador, get_client(settings))
    estado = {k: {"estado": "pending", "detalle": "", "t": None} for k, _ in PASOS}
    inicio: dict[str, float] = {}
    ph_pasos = st.empty()
    logs: list[str] = []
    for ev in copiloto.analizar(texto, Opciones(**opciones)):
        if ev.tipo == "paso_inicio":
            inicio[ev.paso] = time.time()
            estado[ev.paso]["estado"] = "running"
        elif ev.tipo == "paso_fin":
            estado[ev.paso].update(estado="done", detalle=ev.mensaje or estado[ev.paso]["detalle"],
                                   t=time.time() - inicio[ev.paso])
        elif ev.tipo == "progreso":
            estado[ev.paso]["detalle"] = f"{ev.mensaje} · fichas válidas {ev.datos['validos']}/{ev.datos['meta']}"
        elif ev.tipo == "log":
            logs.append(ev.mensaje)
            continue
        elif ev.tipo == "token":
            continue
        elif ev.tipo == "error":
            if ev.paso:
                estado[ev.paso].update(estado="error", detalle=ev.mensaje)
            st.error(ev.mensaje)
        elif ev.tipo == "resultado":
            st.session_state["resultado"] = ev.datos["resultado"]
            cache_resultados.guardar(ev.datos["resultado"], logs, settings, opciones)
        st.session_state["logs"] = logs
        ph_pasos.markdown(render_pasos(estado), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _ejemplos_analizados() -> dict[str, str]:
    """Texto normalizado de cada ejemplo -> archivo con su resultado (data/demo/ejemplos.json)."""
    indice = DEMO_DIR / "ejemplos.json"
    if not indice.exists():
        return {}
    textos = {(e.perfil, e.etiqueta): e.texto for e in EJEMPLOS}  # la misma etiqueta puede estar en ambos perfiles
    return {cache_resultados.normalizar(textos[f["perfil"], f["etiqueta"]]): f["archivo"]
            for f in json.loads(indice.read_text(encoding="utf-8")) if (f["perfil"], f["etiqueta"]) in textos}


def ejemplo_analizado(texto: str) -> dict | None:
    """Resultado guardado del ejemplo, si la descripción es la del ejemplo sin cambios y la configuración la de
    omisión (sin delito elegido); si no, None."""
    archivo = _ejemplos_analizados().get(cache_resultados.normalizar(texto))
    sin_cambios = not opciones["familias"] and all(opciones[k] == v for k, v in OPCIONES_POR_OMISION.items())
    if not (archivo and sin_cambios):
        return None
    with open(DEMO_DIR / archivo, "rb") as f:
        return pickle.load(f)  # archivos del propio repositorio (data/demo), escritos por la aplicación completa


if buscar:
    st.session_state.pop("resultado", None)
    st.session_state.pop("guardado_el", None)
    guardado = (ejemplo_analizado(consulta.strip()) if config.MODO_PUBLICO else None) \
        or cache_resultados.buscar(consulta.strip(), settings, opciones)
    if guardado:
        st.session_state.update(resultado=guardado["resultado"], logs=guardado["logs"], guardado_el=guardado["fecha"])
    elif config.MODO_PUBLICO and st.session_state.get("analisis", 0) >= config.CONSULTAS_POR_SESION:
        st.warning(f"Se ha alcanzado el límite de {config.CONSULTAS_POR_SESION} análisis por sesión de la versión en "
                   "línea, pues la cuota gratuita del modelo es compartida por todos los usuarios. Los ejemplos "
                   "permanecen disponibles; para realizar análisis sin límite, puede instalarse la aplicación "
                   f"completa ([repositorio]({REPOSITORIO})).")
    else:
        st.session_state["analisis"] = st.session_state.get("analisis", 0) + 1
        ejecutar(consulta.strip())
    if "resultado" in st.session_state:
        st.rerun()


# --- Resultado ---
def tarjeta(p) -> None:
    t = p.tarjeta()
    with st.container(border=True):
        st.markdown(f"#### Precedente {p.numero} · `{t['documento']}`")
        if t["no_verificado_qc1"]:
            st.warning("No verificado por QC_1: el control descartó todos los candidatos, por lo que este se "
                       "muestra sin su confirmación. Revíselo con especial cuidado.")
        a, b, c = st.columns(3)
        a.markdown(f"**Toca / expediente**  \n{t['identificador']}  \n**Fecha de publicación**  \n{t['fecha']}")
        b.markdown(f"**Delito**  \n{t['delito']}  \n**Acto impugnado**  \n{t['acto_impugnado']}")
        verificar_sentido = any(v.startswith("sentido") for v in t["verificar"])
        marca = " · verificar" if verificar_sentido else "" if t["sentido_verificado"] else " · sin verificar"
        c.metric("Sentido del fallo", t["sentido_fallo"] + marca,
                 help=AYUDA["sentido_fallo"])
        if t["parte_favorecida"]:
            c.markdown(f"**Parte favorecida:** {t['parte_favorecida']}", help=AYUDA["parte_favorecida"])
        if t["agravios"]:
            st.markdown("**Agravios y su calificación por la Sala**")
            st.markdown("\n".join(f"- {ag}" + (f" — **{cal}**" if cal else "") for ag, cal in t["agravios"]))
        if t["fundamento"]:
            faltan = set(t["articulos_no_encontrados"])
            st.markdown("**Fundamento legal**")
            st.markdown("\n".join(
                f"- {f}" + (" — _no encontrado en la sentencia; verificar_" if extraer_articulos(f) & faltan else "")
                for f in t["fundamento"]))
        for v in t["verificar"]:
            st.caption(f"Verificar: {v}")
        archivo_zip = zip_de_pdf().get(t["documento"])
        st.caption(f"Resolución original: en el [portal del STJ]({PORTAL_STJ}), por materia penal, delito y fecha de "
                   f"publicación ({t['fecha']})" + (f"; o en la copia del repositorio, dentro de [{archivo_zip}]"
                   f"({DESCARGA_PDF}{archivo_zip}), con el nombre de archivo del encabezado." if archivo_zip else "."))
        with st.expander("Ficha completa"):
            st.markdown(p.informe)


res: Resultado | None = st.session_state.get("resultado")
if res:
    guardado_el = st.session_state.get("guardado_el")
    if config.MODO_PUBLICO:
        origen = "Cloudflare Workers AI" if res.modelo.startswith("@cf/") else "equipo local"
        st.caption((f"Ejemplo analizado previamente el {guardado_el.replace('T', ' ')}. " if guardado_el else "")
                   + f"Conceptos y síntesis elaborados con `{res.modelo.rsplit('/', 1)[-1]}` ({origen}). Fichas "
                   "precalculadas en un equipo local con el procedimiento de la evaluación; el registro indica el "
                   "modelo con que se elaboró cada una.")
    elif guardado_el:
        st.caption(f"Resultado guardado el {guardado_el.replace('T', ' ')}")
    st.subheader("Síntesis")
    if res.aviso_cobertura:
        st.warning(res.aviso_cobertura)
    if res.nota_delito:
        st.info(res.nota_delito)
    st.markdown(res.sintesis)
    st.subheader("Precedentes")
    for p in res.precedentes:
        tarjeta(p)
    nombre = re.sub(r"\W+", "_", res.consulta[:40]).strip("_").lower()
    st.download_button("Descargar informe (.md)", res.markdown(),
                       file_name=f"informe_{nombre}_{datetime.now():%Y%m%d_%H%M}.md", mime="text/markdown")

    with st.expander("Detalles técnicos"):
        st.markdown(f"**Conceptos clave:** {res.entidades} · **Tiempo:** {res.segundos:.0f} s · "
                    f"**Llamadas al LLM:** {res.llamadas_llm} · **Modelo:** {res.modelo}")
        st.markdown("**Clasificación de la consulta** " + (
            f"(la búsqueda se filtró por los delitos seleccionados: {', '.join(map(etiqueta_familia, res.familias_elegidas))})"
            if res.familias_elegidas else "(las 3 primeras categorías filtran la búsqueda)"))
        tabla = res.tabla_clasificacion[["categoría", "score_híbrido", "coseno", "jaccard", "voto_recuperación"]]
        st.dataframe(tabla, hide_index=True, width="stretch", column_config={
            "score_híbrido": st.column_config.NumberColumn("score", format="%.3f", help=AYUDA["score_hibrido"]),
            "coseno": st.column_config.NumberColumn(format="%.3f", help=AYUDA["coseno"]),
            "jaccard": st.column_config.NumberColumn(format="%.3f", help=AYUDA["jaccard"]),
            "voto_recuperación": st.column_config.NumberColumn("voto", format="%.3f", help=AYUDA["voto"])})
        st.markdown("**Puntajes de cada precedente**")
        st.dataframe([{"documento": p.candidato.doc_id, "similitud": p.candidato.similitud,
                       "RRF": p.candidato.relevancia, "fuente": p.fuente} for p in res.precedentes],
                     hide_index=True, width="stretch", column_config={
                         "similitud": st.column_config.NumberColumn(format="%.3f", help=AYUDA["similitud"]),
                         "RRF": st.column_config.NumberColumn(format="%.4f", help=AYUDA["rrf"]),
                         "fuente": st.column_config.Column(help=AYUDA["fuente"])})
        if res.descartados:
            st.markdown("**Candidatos descartados**", help=AYUDA["descartados"])
            st.dataframe(res.descartados, hide_index=True, width="stretch")
        if res.veredictos_ambiguos:
            st.caption(f"Veredictos de control no interpretables: {res.veredictos_ambiguos}. {AYUDA['ambiguos']}")
        st.markdown("**Registro**")
        st.code("\n".join(st.session_state.get("logs", [])), language=None)

st.caption(AVISO_LEGAL)
