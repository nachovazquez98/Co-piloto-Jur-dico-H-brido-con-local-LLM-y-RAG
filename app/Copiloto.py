"""Co-piloto Jurídico — demostración en línea (Streamlit Community Cloud).

Muestra los ejemplos de la app ya analizados con el sistema evaluado (`llama3.1:8b` en un equipo local, con la
configuración de la rama main): no carga modelos ni la base de sentencias, por eso cabe en el plan gratuito. Los
resultados están en `data/demo/` (`python app/exportar_demo.py` los copia de la caché local de la app completa).

Ejecutar desde la raíz del repositorio:
    streamlit run app/Copiloto.py
"""

from __future__ import annotations

import json
import pickle
import random
import re
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))  # el paquete se usa sin instalar (Streamlit Community Cloud)

import streamlit as st  # noqa: E402

from copiloto_juridico.ayudas import AYUDA, AVISO_LEGAL  # noqa: E402
from copiloto_juridico.ejemplos import PERFILES, ejemplos_de  # noqa: E402
from copiloto_juridico.evaluacion.familias import etiqueta_familia  # noqa: E402
from copiloto_juridico.fichas import extraer_articulos  # noqa: E402
from copiloto_juridico.pipeline import Resultado  # noqa: E402

st.set_page_config(page_title="Co-piloto Jurídico", page_icon="⚖️", layout="wide")

from ui_common import inject_css  # noqa: E402

DEMO_DIR = RAIZ / "data" / "demo"
REPOSITORIO = "https://github.com/nachovazquez98/Co-piloto-Jur-dico-H-brido-con-local-LLM-y-RAG"


@st.cache_data(show_spinner=False)
def _analizados() -> dict[str, dict]:
    filas = json.loads((DEMO_DIR / "ejemplos.json").read_text(encoding="utf-8"))
    return {f["etiqueta"]: f for f in filas}


@st.cache_resource(show_spinner=False)
def _guardado(archivo: str) -> dict:
    with open(DEMO_DIR / archivo, "rb") as f:
        return pickle.load(f)  # archivos del propio repositorio (data/demo), escritos por la app completa


inject_css()
st.sidebar.info("**Demostración en línea.** Muestra los ejemplos ya analizados con `llama3.1:8b` en un equipo "
                "local. Para analizar un caso propio, instale la app completa (rama `main`): la descripción del "
                f"caso no sale del equipo. [Repositorio]({REPOSITORIO})")

st.title("⚖️ Co-piloto Jurídico")
st.markdown("Recuperación y análisis de precedentes de las Salas Penales del Supremo Tribunal de Justicia del Estado "
            "de Jalisco en el recurso de apelación, para dos perfiles de usuario: el abogado (defensor o asesor "
            "jurídico de la víctima) y el tribunal de alzada. El sistema localiza las resoluciones más afines a la "
            "descripción del caso y elabora una ficha de cada una. En esta demostración, la descripción es la de "
            "uno de los ejemplos, ya analizado; la página **Cómo funciona** expone el método.")


def _reiniciar() -> None:
    st.session_state.pop("resultado", None)


def _cambiar_perfil() -> None:
    st.session_state.pop("ejemplo", None)
    _reiniciar()


def _otro_ejemplo() -> None:
    st.session_state["ejemplo"] = random.choice([k for k in por_etiqueta if k != st.session_state.get("ejemplo")])
    _reiniciar()


perfil = st.radio("Perfil de usuario", list(PERFILES), format_func=PERFILES.get, key="perfil", horizontal=True,
                  on_change=_cambiar_perfil)
analizados = _analizados()
por_etiqueta = {e.etiqueta: e for e in ejemplos_de(perfil) if e.etiqueta in analizados}
col_ej, col_otro = st.columns([5, 1], vertical_alignment="bottom")
etiqueta = col_ej.selectbox("Ejemplo", list(por_etiqueta), key="ejemplo", on_change=_reiniciar)
col_otro.button("Otro ejemplo", on_click=_otro_ejemplo, width="stretch",
                help="Carga al azar otro ejemplo del perfil de usuario elegido")
st.text_area("Descripción del caso", value=por_etiqueta[etiqueta].texto, height=140, disabled=True)
if st.button("Buscar precedentes", type="primary"):
    guardado = _guardado(analizados[etiqueta]["archivo"])
    st.session_state.update(resultado=guardado["resultado"], logs=guardado["logs"], guardado_el=guardado["fecha"])


# --- Resultado ---
def tarjeta(p) -> None:
    t = p.tarjeta()
    with st.container(border=True):
        st.markdown(f"#### Precedente {p.numero} · `{t['documento']}`")
        if t["no_verificado_qc1"]:
            st.warning("No verificado por QC_1: el control lo descartó, pero se muestra porque descartó todos los "
                       "candidatos. Revíselo con especial cuidado.")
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
            st.markdown("**Agravios y cómo los calificó la Sala**")
            st.markdown("\n".join(f"- {ag}" + (f" — **{cal}**" if cal else "") for ag, cal in t["agravios"]))
        if t["fundamento"]:
            faltan = set(t["articulos_no_encontrados"])
            st.markdown("**Fundamento legal**")
            st.markdown("\n".join(
                f"- {f}" + (" — _no encontrado en la sentencia, verificar_" if extraer_articulos(f) & faltan else "")
                for f in t["fundamento"]))
        for v in t["verificar"]:
            st.caption(f"Verificar: {v}")
        with st.expander("Ficha completa"):
            st.markdown(p.informe)


res: Resultado | None = st.session_state.get("resultado")
if res:
    st.caption(f"Análisis realizado el {st.session_state['guardado_el'].replace('T', ' ')} con `{res.modelo}` en un "
               f"equipo local ({res.segundos:.0f} s); la demostración muestra el resultado guardado.")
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
