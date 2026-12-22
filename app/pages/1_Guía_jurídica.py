"""Página "Guía jurídica": objeto del sistema, procedimiento de consulta e interpretación de los resultados, sin
detalle técnico (este se expone en "Documentación técnica")."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
importlib.import_module("arranque")  # ruta de src/ y modo de ejecución, antes de copiloto_juridico

from copiloto_juridico import config  # noqa: E402
from copiloto_juridico.ayudas import AVISO_LEGAL, AYUDA, GLOSARIO  # noqa: E402

st.set_page_config(page_title="Guía jurídica · Co-piloto Jurídico", page_icon="⚖️", layout="wide")
from ui_common import PORTAL_STJ, VERSION_PDF, inject_css, zip_de_pdf  # noqa: E402

inject_css()

st.title("Guía jurídica")
st.markdown("Esta guía expone el objeto del sistema, el procedimiento de consulta y los criterios para interpretar "
            "sus resultados. La arquitectura del sistema y su evaluación se describen en la página **Documentación "
            "técnica**.")

st.header("Objeto y alcance")
st.markdown("El sistema apoya la preparación o la contestación del recurso de apelación ante las Salas Penales del "
            "Supremo Tribunal de Justicia del Estado de Jalisco. A partir de la descripción de un caso, localiza las "
            "resoluciones públicas del propio Tribunal que resolvieron supuestos afines y elabora una ficha de cada "
            "una: delito, acto impugnado, apelante, agravios y su calificación, sentido del fallo y fundamento legal. "
            "El corpus comprende exclusivamente resoluciones en **materia penal**.\n\n"
            "Atiende dos perfiles de usuario: el **abogado**, defensor o asesor jurídico de la víctima, que es el "
            "usuario principal, y el **tribunal de alzada**, que contrasta el criterio de las Salas en supuestos "
            "semejantes.\n\n"
            "El sistema **no** pronostica el resultado del asunto, no redacta agravios y no sustituye la lectura "
            "íntegra de la resolución ni el criterio del abogado.")

st.header("Procedimiento de consulta")
st.markdown("""
1. **Perfil y descripción del caso.** Seleccione el perfil de usuario y describa los hechos, el delito imputado, la
   resolución que se impugna y los motivos de inconformidad. También puede partir de un ejemplo del perfil.
2. **Delito (opcional).** El sistema sugiere los delitos que deduce de la descripción. La sugerencia es orientativa:
   puede aceptarse, modificarse, ampliarse a varios delitos o dejarse sin selección. Si la selección no concuerda con
   los hechos descritos, el sistema lo advierte.
3. **Búsqueda de precedentes.** El avance del análisis se muestra en cinco pasos.
4. **Síntesis.** Indica la parte favorecida en cada precedente y los argumentos que la Sala acogió o desestimó, con
   la cita del precedente correspondiente ([P1], [P2]…).
5. **Fichas de los precedentes.** Cada ficha resume una resolución. Consulte la resolución original antes de citar
   un precedente, en especial cuando la ficha presente la leyenda **verificar**.
6. **Informe.** El análisis completo puede descargarse en formato Markdown.
""")

st.header("Tratamiento de la consulta")
st.markdown("""
1. **Identificación del planteamiento.** Se identifican en la descripción el delito, con su modalidad, y el problema
   procesal planteado (por ejemplo, la vinculación a proceso o la prisión preventiva).
2. **Delimitación por delito.** Se determinan las familias de delito pertinentes, o se emplean las que seleccione el
   usuario, y la búsqueda se limita a las resoluciones de esas familias.
3. **Localización de resoluciones.** Se localizan las resoluciones cuyos hechos y términos jurídicos se asemejan a
   la descripción; si la consulta indica la resolución apelada, se anteponen las del mismo delito y el mismo acto
   impugnado.
4. **Ficha de cada resolución.** La ficha se elabora exclusivamente con el texto de la resolución y se contrasta con
   este: el sentido del fallo, con los puntos resolutivos; cada artículo citado, con el texto de la sentencia; el
   delito, con la familia buscada.
5. **Síntesis.** Se determina, conforme a reglas, qué parte obtuvo resolución favorable en cada precedente, y se
   exponen los argumentos que la Sala acogió o desestimó, con la cita de cada precedente. No se formula pronóstico.
""")

st.header("Interpretación de los resultados")
st.markdown(f"""
- **Toca o expediente y fecha de publicación:** identifican la resolución en el portal del Supremo Tribunal de
  Justicia.
- **Delito y acto impugnado:** según la ficha de la resolución.
- **Sentido del fallo:** {AYUDA["sentido_fallo"]}
- **Parte favorecida:** {AYUDA["parte_favorecida"]}
- **Agravios y su calificación:** argumentos del apelante y su calificación por la Sala (fundados, infundados o
  inoperantes).
- **Fundamento legal:** artículos que invoca la resolución. La leyenda *no encontrado en la sentencia; verificar*
  indica que el artículo no se localizó en el texto.
- **Avisos:** el sistema advierte cuando no localiza precedentes del mismo tipo penal, cuando el delito seleccionado
  no concuerda con los hechos descritos y cuando la consulta no corresponde a la materia penal.
""")

st.header("Consulta de la resolución original")
pdfs = zip_de_pdf()
st.markdown(f"""
El encabezado de cada ficha indica el nombre del archivo de la resolución, formado por su fecha y hora de
publicación, la materia y el delito. La resolución original puede obtenerse por dos vías:

1. **Portal del Supremo Tribunal de Justicia** ([{PORTAL_STJ.split("//")[1]}]({PORTAL_STJ})): seleccione la materia
   penal y el delito, y localice la resolución por su fecha de publicación o por el número de toca que consigna la
   ficha.
2. **Copia del repositorio del proyecto:** cuando la resolución forma parte de ella, la ficha indica el archivo ZIP
   que la contiene; dentro de este, el PDF lleva el mismo nombre que el encabezado de la ficha. Para un estudio más
   amplio, los {len(pdfs):,} PDF de la copia pueden descargarse completos en los 15 archivos ZIP de la
   [versión v11.2]({VERSION_PDF}) (alrededor de 1.2 GB en total). Las resoluciones que no figuran en la copia se
   consultan en el portal.
""")

st.header("Glosario")
for termino, definicion in GLOSARIO.items():
    st.markdown(f"**{termino}.** {definicion}")

st.header("Confidencialidad")
if config.MODO_PUBLICO:
    st.markdown("En el modo público (en línea), la descripción de un caso propio se transmite a Cloudflare Workers "
                "AI, que declara no utilizarla para entrenar modelos ni conservarla. **Se recomienda no incluir "
                "nombres ni datos personales.** En el modo privado, que se instala desde el repositorio del "
                "proyecto, la aplicación se ejecuta íntegramente en el equipo del usuario: la descripción no sale de "
                "él, lo que resguarda el secreto profesional.")
else:
    st.markdown("En el modo privado, la aplicación se ejecuta íntegramente en el equipo del usuario: la descripción "
                "del caso no se envía a ningún servicio externo, lo que resguarda el secreto profesional.")
st.markdown("Los datos personales que el Supremo Tribunal de Justicia suprimió en la versión pública de sus "
            "resoluciones ([eliminado]) no se infieren.")

st.header("Limitaciones")
st.markdown("""
- La evaluación del sistema se apoya en la categoría que asignó el Supremo Tribunal de Justicia y en el texto de las
  resoluciones, no en la valoración de penalistas sobre la utilidad de cada precedente.
- Algunos tipos penales cuentan con escasas resoluciones; cuando ningún precedente corresponde al delito detectado,
  el sistema lo advierte.
- Las fichas las elabora un modelo de lenguaje y pueden contener errores; por ello se contrastan con el texto de la
  resolución y se señalan las discrepancias.
- Cuando una resolución es extensa, su ficha se elabora con el inicio, el estudio de los agravios y los puntos
  resolutivos.
- Los documentos digitalizados sin capa de texto no se procesan.
""")

st.divider()
st.caption(AVISO_LEGAL)
