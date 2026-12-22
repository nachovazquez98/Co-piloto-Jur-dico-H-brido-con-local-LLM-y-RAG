"""Textos de ayuda de la interfaz: una frase por número que ve el usuario, y el glosario jurídico breve.

Se centralizan aquí para que la pantalla principal, la Guía jurídica y la Documentación técnica usen las mismas
definiciones.
"""

from . import config

AYUDA = {
    "similitud": ("Coseno entre la consulta y el fragmento más semejante de la sentencia. Con este modelo, los "
                  "valores se concentran entre 0.75 y 0.90: sirven para ordenar los resultados y no expresan un "
                  "porcentaje."),
    "rrf": (f"Posición combinada en la búsqueda semántica y en la literal (BM25); el valor máximo, "
            f"{2 / config.RRF_K:.3f}, corresponde al primer lugar en ambas. No expresa una probabilidad."),
    "score_hibrido": "Puntaje que ordena las categorías dentro de esta consulta; no expresa una probabilidad.",
    "coseno": "Similitud semántica entre la consulta y el nombre de la categoría (embeddings).",
    "jaccard": ("Proporción de palabras que comparten los conceptos clave y el nombre de la categoría, respecto del "
                "total de palabras distintas de ambos."),
    "voto": "Presencia relativa de sentencias de esa categoría entre las recuperadas (1 = la más representada).",
    "fuente": ("Filtro estricto: sentencia de los delitos seleccionados o, sin selección, de una de las 3 familias "
               "detectadas. Búsqueda amplia: incorporada sin filtro porque el filtro arrojó candidatos insuficientes."),
    "delito": ("Opcional. Sin selección, el sistema deduce el delito de la descripción y busca en las 3 familias más "
               "probables. Con uno o varios delitos seleccionados, solo se buscan sentencias de esos delitos (si son "
               "escasas, se complementan con las más semejantes de otros delitos, identificadas como búsqueda "
               "amplia). "
               "Entre paréntesis, el número de sentencias disponibles de cada uno."),
    "descartados": ("Candidatos eliminados por los controles. Un número elevado de descartes sugiere una consulta "
                    "ambigua o un tema con escasa cobertura en el corpus."),
    "ambiguos": "La respuesta del control no pudo interpretarse como SÍ o NO; el candidato no se descartó.",
    "sentido_fallo": ("Se obtiene de los puntos resolutivos de la sentencia cuando es posible. «Verificar»: la ficha "
                      "elaborada por el modelo indica un sentido distinto. «Sin verificar»: no se localizaron los "
                      "puntos resolutivos y el sentido es el que extrajo el modelo; conviene confirmarlo en la "
                      "sentencia."),
    "parte_favorecida": ("Parte que obtuvo la resolución de la Sala, deducida del apelante y del sentido del fallo: "
                         "si apeló la defensa y la Sala confirmó, la acusación; si revocó, el acusado."),
}

GLOSARIO = {
    "Recurso de apelación": ("Medio de impugnación por el que la parte inconforme solicita a la Sala Penal que "
                             "confirme, modifique o revoque una resolución del juez de primera instancia."),
    "Toca": "Expediente que abre la Sala para resolver un recurso. Cada documento del corpus es la resolución de un toca.",
    "Acto impugnado": ("Resolución que se apela: auto de vinculación o de no vinculación a proceso, medida cautelar "
                       "(p. ej. prisión preventiva), sobreseimiento o sentencia definitiva."),
    "Apelante": "Parte que interpone el recurso: la defensa, el Ministerio Público o la víctima u ofendido (o su asesor jurídico).",
    "Agravios": ("Argumentos del apelante contra la resolución impugnada. La Sala los califica como fundados (le asiste "
                 "la razón), infundados (carecen de razón) o inoperantes (no pueden analizarse o no combaten las "
                 "consideraciones de la resolución)."),
    "Puntos resolutivos": "Parte final de la sentencia que contiene la decisión de la Sala; de ahí se lee el sentido del fallo.",
    "Sentido del fallo": ("Resultado del recurso: la Sala confirma, modifica o revoca la resolución apelada, u ordena "
                          "reponer el procedimiento."),
    "Familia de delito": ("Agrupación de los tipos penales que registra el portal del STJ (p. ej. robo calificado y robo "
                          "equiparado pertenecen a la familia robo). La familia «otros» reúne los tipos que no "
                          "encuadran en ninguna de las demás."),
    "Precedente y jurisprudencia": ("Las resoluciones del STJ no constituyen jurisprudencia obligatoria: muestran el "
                                    "criterio aplicado por la Sala y sirven como argumento orientador."),
    "Datos testados": "Datos personales suprimidos por el STJ en la versión pública ([eliminado]); el sistema nunca los infiere.",
}

# Fundamentos técnicos que expone la página "Documentación técnica".
FUNDAMENTOS = {
    "Fragmentos y embeddings": (
        "Cada sentencia se divide en fragmentos de 1,500 caracteres (alrededor de 400 palabras-unidad o «tokens»), "
        "con un traslape de 200 caracteres para no partir una idea en la frontera. El modelo que representa el "
        "significado solo admite 512 tokens por texto; el excedente quedaría sin representar. Cada fragmento se "
        "convierte en un *embedding*: una lista de 768 números que resume su significado, de modo que dos textos "
        "que dicen lo mismo con palabras distintas quedan cercanos. El modelo es `multilingual-e5-base`, entrenado "
        "para español y otros idiomas, y lo bastante ligero para ejecutarse en el mismo equipo que el modelo de "
        "lenguaje. Las sentencias penales se indexan completas."),
    "Base vectorial (ChromaDB)": (
        "Los embeddings se guardan en una base vectorial local (ChromaDB) con un índice HNSW, que permite encontrar "
        "en milisegundos los fragmentos más cercanos a la consulta entre más de 200 mil, y filtrar por delito. Se "
        "construye en el primer arranque a partir del índice incluido en el repositorio y no requiere servidor."),
    "Búsqueda literal (BM25)": (
        "En paralelo se ejecuta una búsqueda por palabras (BM25): otorga más peso a los términos que aparecen en la "
        "sentencia y que son poco frecuentes en el resto del corpus. Complementa a la búsqueda semántica porque "
        "respeta coincidencias exactas, como el nombre del delito («robo calificado» frente a «robo equiparado») o "
        "una figura procesal."),
    "Fusión de resultados (RRF)": (
        "Las dos listas (semántica y literal) se combinan con *Reciprocal Rank Fusion*: cada sentencia suma "
        "1 / (60 + su posición) en cada lista. Se usa la posición y no el puntaje porque ambas búsquedas miden en "
        "escalas distintas; las sentencias que ocupan posiciones altas en ambas listas son las más consistentes."),
    "Clasificación por familia de delito": (
        "Antes de buscar, el sistema estima a qué familia de delito corresponde la consulta combinando la similitud "
        "semántica con el nombre de cada familia, las palabras en común y el delito de las sentencias más parecidas. "
        "La búsqueda se concentra en las 3 familias más probables, o en los delitos que seleccione el usuario."),
    "Controles de calidad": (
        "Orden: si la consulta nombra la resolución que se apela, primero van los precedentes del mismo delito y la "
        "misma resolución impugnada. QC_1 (opcional, en Configuración): el modelo de lenguaje verifica que cada "
        "candidata trate el mismo delito o el mismo problema procesal; está desactivado porque en la evaluación no "
        "modificó los precedentes mostrados e incrementa el tiempo de análisis. Ficha: el modelo extrae, solo del texto de la resolución, los datos del recurso en un formato fijo. "
        "Verificaciones automáticas: el sentido del fallo se contrasta con los puntos resolutivos, cada artículo "
        "citado se busca en la sentencia y QC_2 comprueba que el delito de la ficha corresponda a las familias "
        "buscadas. Las discrepancias se señalan con **verificar**."),
    "Modelos y confidencialidad": (
        "El modelo de lenguaje (`llama3.1:8b`) y el de embeddings se ejecutan en el propio equipo mediante Ollama: "
        "la descripción del caso no se envía a ningún servicio externo, lo que resguarda el secreto profesional. "
        "Las respuestas son reproducibles (temperatura 0 y semilla fija). Las fichas se calculan de antemano; las "
        "pocas que el modelo principal no completó las elabora un modelo de respaldo (`qwen2.5:7b`), y el registro "
        "del análisis indica con qué modelo se hizo cada una."),
}

if config.MODO_PUBLICO:  # versión web (rama web): sin ChromaDB y con el modelo de lenguaje en un servicio externo
    FUNDAMENTOS = {("Búsqueda semántica exacta" if k == "Base vectorial (ChromaDB)" else k): v
                   for k, v in FUNDAMENTOS.items()}
    FUNDAMENTOS["Búsqueda semántica exacta"] = (
        "En esta versión en línea no se emplea la base vectorial (ChromaDB), cuyo requerimiento de memoria excede el "
        "del servicio gratuito de alojamiento: la consulta se compara con todos los fragmentos de las sentencias que "
        "satisfacen el filtro (búsqueda exacta), con el modelo de embeddings en media precisión. En las consultas de "
        "desarrollo, los precedentes mostrados no variaron de forma significativa respecto de la versión local "
        "(experimento version-web).")
    FUNDAMENTOS["Modelos y confidencialidad"] = (
        "En esta versión en línea, la extracción de conceptos y la síntesis las realiza el modelo Gemma 4 "
        "(`gemma-4-26b-a4b-it`) en Cloudflare Workers AI, en su modalidad gratuita; los ejemplos se analizaron "
        "previamente con la misma configuración. La descripción de un caso propio se transmite a Cloudflare, que declara no utilizarla para entrenar modelos ni conservarla. Se recomienda no "
        "incluir nombres ni datos personales. Las fichas son las precalculadas en un equipo local con `llama3.1:8b` "
        "(y `qwen2.5:7b` como respaldo), con el mismo prompt y los mismos parámetros que en la evaluación. La "
        "aplicación completa (rama main) ejecuta el modelo en el propio equipo, por lo que la descripción no sale de "
        "él.")

AVISO_LEGAL = ("Herramienta académica de apoyo basada en sentencias públicas del Supremo Tribunal de Justicia del "
               "Estado de Jalisco. No constituye asesoría jurídica ni sustituye la lectura de la resolución original "
               "ni el criterio profesional del abogado.")
