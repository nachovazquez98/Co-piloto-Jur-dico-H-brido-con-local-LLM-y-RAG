<div align="center">

# ⚖️ Co-piloto Jurídico

**Búsqueda y análisis de precedentes penales de apelación del Supremo Tribunal de Justicia de Jalisco, con búsqueda
híbrida (embeddings + BM25), un modelo de lenguaje local o en línea y una interfaz web.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-App_web-ff4b4b?logo=streamlit)
![Ollama](https://img.shields.io/badge/Ollama-LLM_local-blueviolet)
![Version](https://img.shields.io/badge/versión-11.3.0-informational)
![License](https://img.shields.io/badge/licencia-MIT-green)

</div>

---

> **En línea:** [copiloto-juridico-penal.streamlit.app](https://copiloto-juridico-penal.streamlit.app), en modo
> público y de acceso gratuito. La misma aplicación se instala en el propio equipo (modo privado), también en Windows.

## Objeto y alcance

El portal del Supremo Tribunal de Justicia del Estado de Jalisco (STJ) localiza las sentencias por categoría del
delito, toca o fecha; conocer los hechos, los agravios y cómo los calificó la Sala exige leer cada resolución. A
partir de la descripción de un caso, el sistema recupera las resoluciones penales más afines, elabora una ficha de
cada una (delito, acto impugnado, agravios y su calificación, sentido del fallo, fundamento legal) y una síntesis
comparativa. En el modo privado todo se ejecuta en el propio equipo y la descripción del caso no sale de él.

| Perfil | Uso del sistema |
|---|---|
| **Abogado** (defensor o asesor jurídico de la víctima) — usuario principal | Precedentes en que la Sala calificó agravios semejantes como fundados, infundados o inoperantes |
| **Tribunal de alzada** (Sala Penal) | Contraste del criterio de las Salas en supuestos semejantes; el sentido de la resolución corresponde exclusivamente a la Sala |

La consulta de una persona sin formación jurídica queda fuera del alcance: no tiene perfil ni se ha evaluado. El
sistema no pronostica el resultado, no redacta agravios y no sustituye la lectura de la resolución original. Las
resoluciones del STJ son precedentes orientadores, no jurisprudencia obligatoria.

## Modos de ejecución

Una sola aplicación, con la misma funcionalidad en dos modos; [`app/arranque.py`](app/arranque.py) elige el modo al
arrancar. Un cambio de comportamiento corresponde a una bifurcación (*fork*) del repositorio, no a la configuración.

| | Modo privado (predeterminado) | Modo público (en línea) |
|---|---|---|
| Conceptos clave y síntesis | `llama3.1:8b` en Ollama, en el propio equipo | Gemma 4 (`@cf/google/gemma-4-26b-a4b-it`) en [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) |
| Fichas | precalculadas con `llama3.1:8b` (2,493 de las 2,495 sentencias) | las mismas |
| Búsqueda semántica | ChromaDB (HNSW) | exacta con NumPy; embeddings en media precisión |
| Ejemplos | se analizan al cargarlos | ya analizados con la misma configuración ([`app/exportar_demo.py`](app/exportar_demo.py)) |
| Análisis por sesión | sin límite | 5 |
| Descripción del caso | no sale del equipo | se transmite a Cloudflare, que declara no utilizarla para entrenar modelos ni conservarla |
| Activación | por omisión | secreto `COPILOTO_LLM_API_KEY` en Streamlit o `COPILOTO_MODO_PUBLICO=true` |

En el modo público, con los 20 ejemplos, un análisis consumió entre 24.8 y 36.9 neuronas de Workers AI en dos
llamadas y tardó unos 10 s ([`app/medir_neuronas.py`](app/medir_neuronas.py),
[resultado](evaluacion/resultados/20261221-225517_6b82e12_neuronas-web.jsonl)); la cuota gratuita de 10,000 neuronas
diarias (se restablece a las 00:00 UTC) alcanza para unos 270 análisis. La tarifa de Gemma 4 (9,091 neuronas por
millón de tokens de entrada y 27,273 de salida) es menor que la de `llama-3.1-8b-instruct` (25,608 y 75,147), que
Cloudflare declaró obsoleto: con este, los mismos análisis costarían una mediana de 91 neuronas, unos 110 al día
([tarifas](https://developers.cloudflare.com/workers-ai/platform/pricing/)). Para caber en los 2.7 GB de memoria de
Streamlit Community Cloud se sustituyen la búsqueda y la precisión; pico medido en arranque en frío y tras un análisis
en vivo: 2,189 MB ([`app/medir_memoria.py`](app/medir_memoria.py)). Ambas sustituciones se evaluaron (ver
[Resultados](#resultados)).

**Publicación del modo público.** (1) En Cloudflare, con una cuenta gratuita, se crea en el panel de Workers AI un
token de API con permiso de Workers AI y se copia el identificador de la cuenta. (2) En
[share.streamlit.io](https://share.streamlit.io), *Create app* → *Yup, I have an app*: este repositorio, rama `main`,
archivo `app/Copiloto.py`; en *Advanced settings*, Python 3.12 y, en *Secrets*:

```toml
COPILOTO_LLM_BASE_URL = "https://api.cloudflare.com/client/v4/accounts/<identificador de la cuenta>/ai/v1"
COPILOTO_LLM_API_KEY = "<token de Workers AI>"
```

La credencial activa el modo público; las dependencias se toman de `app/requirements.txt`. Los secretos nunca se
guardan en el repositorio (en el propio equipo, `.streamlit/secrets.toml` está excluido de git). Con las mismas
credenciales en el entorno, `python app/exportar_demo.py` vuelve a analizar los 20 ejemplos en modo público (unas 630
neuronas) y copia los resultados a `data/demo/`.

## Instalación (modo privado)

Requisitos: Python 3.10+ y [Ollama](https://ollama.com) con `llama3.1:8b` (4.9 GB). Una GPU NVIDIA de 8 GB acelera
todo, pero no es obligatoria.

```bash
git clone https://github.com/nachovazquez98/Co-piloto-Jur-dico-H-brido-con-local-LLM-y-RAG.git
cd Co-piloto-Jur-dico-H-brido-con-local-LLM-y-RAG
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
ollama pull llama3.1:8b
streamlit run app/Copiloto.py
```

**Windows:** instala [Python 3.12](https://www.python.org/downloads/windows/) (marca *Add python.exe to PATH*) y
[Ollama](https://ollama.com/download/windows), descarga el proyecto (`git clone` o *Code → Download ZIP*) y haz doble
clic en `windows\instalar.bat` una sola vez (dependencias y modelo de 4.9 GB); después, `windows\iniciar.bat` abre la
app en el navegador.

El repositorio trae todo lo que la app necesita: el texto de las 2,495 sentencias (`data/corpus/`), sus embeddings
(`data/indice/`) y las fichas precalculadas (`data/fichas/`). En el primer arranque se descarga el modelo de
embeddings (~1 GB) y se construye la base local (unos minutos); después la app abre en unos 8 s.

**PDF originales (opcional).** No están en git: solo se necesitan para reconstruir el corpus. Se descargan de la
versión publicada [`v11.2`](https://github.com/nachovazquez98/Co-piloto-Jur-dico-H-brido-con-local-LLM-y-RAG/releases/tag/v11.2)
(15 ZIP, 1.2 GB):

```bash
for i in $(seq -w 1 15); do
  curl -LO https://github.com/nachovazquez98/Co-piloto-Jur-dico-H-brido-con-local-LLM-y-RAG/releases/download/v11.2/sentencias-penales-pdf-$i-de-15.zip
done
for f in sentencias-penales-pdf-*-de-15.zip; do unzip -q -o "$f" -d data/raw/; done
```

Para leer PDF escaneados al construir el corpus hacen falta `tesseract` (con el modelo de español `spa`) y
`pdftoppm` (poppler); sin ellos, esas páginas se omiten.

## Uso

1. Se elige el **perfil** y se describe el caso (hechos, delito, resolución apelada y agravios), o se carga un
   ejemplo.
2. Se pulsa **Buscar precedentes**.
3. Se leen la síntesis y las tarjetas. Donde aparezca **verificar** o **sin verificar**, debe revisarse la sentencia
   original antes de citarla. El informe se descarga en Markdown.

La página **Guía jurídica** explica al abogado el uso, la lectura de la ficha y cómo obtener la resolución original
(en el portal del STJ o en el ZIP de la versión `v11.2` que indica cada ficha); la **Documentación técnica** expone la
arquitectura y la evaluación, también la del modo público.

## Cómo funciona

| Paso | Entrada → salida | Técnica |
|---|---|---|
| 1. Conceptos clave | consulta → delito + problema procesal | `llama3.1:8b` en Ollama (privado) o Gemma 4 en Workers AI (público) |
| 2. Clasificación | consulta → 3 familias de delito más probables | coseno de embeddings + Jaccard de lemas + voto de las sentencias recuperadas |
| 3. Búsqueda | familias o delitos elegidos → hasta 30 candidatas | `multilingual-e5-base` (ChromaDB, o NumPy en el modo público) + BM25, fusión RRF |
| 4. Fichas | candidata → ficha penal | orden por familia y acto impugnado; ficha en una llamada (JSON validado); sentido del fallo por reglas, artículos contra el texto, QC_2 por familia |
| 5. Síntesis | fichas → respuesta | parte favorecida por reglas; el LLM resume, solo con las fichas, los argumentos que la Sala aceptó o rechazó, sin pronosticar |

**Datos:** 2,495 sentencias penales públicas del STJ (máximo 30 por tipo de delito); sus 546 tipos del portal se
agrupan en 25 familias ([`evaluacion/familias_penal.csv`](evaluacion/familias_penal.csv)).

## Resultados

Partición de prueba, una sola corrida por comando (congelado `a15b83c852281010`, commit `4b1529e`), 46 consultas,
IC 95 %. No hubo abogados disponibles: la referencia es automática (categoría del STJ, reglas sobre el texto y un juez
LLM) y se describe en [`evaluacion/README.md`](evaluacion/README.md).

| Qué se mide | Resultado | Corrida |
|---|---|---|
| Familia correcta entre las 3 del filtro (Hit@3) | **0.717** [0.575, 0.827]; línea base k-NN 0.435 (+0.283, significativa) | `20261121-032545_4b1529e_recuperacion` |
| Búsqueda híbrida (nDCG@5) | 0.285; BM25 0.243; embeddings 0.304; diferencias no significativas | `20261121-032545_4b1529e_recuperacion` |
| Exactitud de la ficha | familia **0.917**, acto impugnado 0.883, apelante 0.830, sentido del fallo 0.722 | `20261121-032553_4b1529e_fichas-referencia` |
| Fundamento legal de la ficha | precisión **0.644**; exhaustividad 0.133 (la ficha resume los principales) | `20261121-032553_4b1529e_fichas-referencia` |
| Ahorro de trabajo (sentencias que hay que abrir para encontrar 3 útiles) | mediana 22 frente a 31 en el portal | `20261121-032625_4b1529e_esfuerzo` |
| Robustez (8 consultas difíciles) | 8/8 terminan; ninguna síntesis pronostica; ningún archivo guarda datos personales | `20261121-053544_4b1529e_robustez` |

**Después de la evaluación final**, en la partición de desarrollo y por pares (detalle en
[`CHANGELOG.md`](CHANGELOG.md)):

- **Precedentes que ve el usuario:** con el orden por familia y acto impugnado, P@3 **0.410** frente a 0.248 sin ese
  orden (+0.162 [+0.077, +0.248]) (`20261124-014247_0f2894a_precedentes`).
- **QC_1 apagado por defecto:** no cambia los precedentes mostrados (P@3 0.410 con y sin él) y la consulta pasa de
  30.8 s a **17.1 s** (p50) y de 5 a 2 llamadas al modelo (`20261124-020004_2e50981_latencia`). Sigue disponible en
  Configuración.
- **Descartados**, por no mejorar o empeorar otra medida: QC_1 con `qwen2.5:7b` o sin razonar, dos variantes de la
  ficha para el fundamento legal y la síntesis con ejemplos.

| Latencia por consulta (10 ejemplos, RTX 4060 8 GB) | Total p50 | Total p95 | Llamadas al LLM | Corrida |
|---|---|---|---|---|
| Ficha en dos llamadas + QC_2 con el LLM | 321 s | 847 s | 17 | `20261112-175942_c78b576` |
| Ficha en una llamada + QC_2 por reglas | 138 s | 168 s | 8 | `20261112-173610_0a20152` |
| Además, fichas precalculadas | 31 s | 53 s | 5 | `20261121-052935_4b1529e` |
| Además, QC_1 apagado (la app) | **17 s** | **35 s** | 2 | `20261124-020004_2e50981` |

**Modo público**, en desarrollo (39 consultas, bootstrap pareado frente al modo privado; criterio: no empeorar de
forma significativa ninguna métrica):

| Sustitución | Resultado |
|---|---|
| Búsqueda exacta y media precisión frente a ChromaDB ([`version-web`](evaluacion/resultados/20261220-225342_c93b0a5_version-web.md)) | P@3 +0.017 [−0.034, +0.077]; nDCG@5 −0.008 [−0.059, +0.054]; sin diferencia significativa |
| Gemma 4 frente a llama3.1:8b, con las mismas fichas y la misma base ([`version-web-llm`](evaluacion/resultados/20261222-004222_ec41975_version-web-llm.md)) | P@3 −0.009 [−0.051, +0.026]; nDCG@3 −0.005 [−0.048, +0.036]; afirmaciones de la síntesis con cita válida 0.796 frente a 0.683: +0.113 [−0.008, +0.225]; ninguna diferencia es significativa y ninguna síntesis pronostica |
| Robustez, 8 consultas difíciles ([`robustez`](evaluacion/resultados/20261221-224939_c98105b_robustez.md)) | Igual que con llama3.1:8b: avisa en los 3 casos ajenos a la materia penal y no pronostica, tampoco ante instrucciones incluidas en el texto |

Los conceptos clave de Gemma 4 difieren de los de llama3.1:8b en las 39 consultas, pero la recuperación casi no
cambia. Una primera medición le atribuía una diferencia de −0.068 en P@3: 21 de sus 117 precedentes no tenían
juicio en la referencia, armada con los resultados de llama3.1:8b, y contaban como no relevantes, entre ellos
sentencias del delito correcto. El experimento informa ahora los precedentes sin juicio de cada variante y
`jueces --ampliar-desde` los incorpora a la referencia con las mismas reglas
([antes](evaluacion/resultados/20261221-235805_ec41975_version-web-llm.md),
[referencia](evaluacion/resultados/20261222-004106_ec41975_referencias.md)). Sin una diferencia que corregir, no
se ajustó el prompt de conceptos para Gemma 4.

## Limitaciones

- **Cobertura:** muchos tipos penales tienen una o ninguna sentencia; la app avisa cuando no hay precedentes de las
  familias detectadas o la consulta no parece penal.
- **Consultas que no nombran el acto impugnado:** la precisión de los precedentes cae (P@3 0.246 frente a 0.567 en
  desarrollo); la app pide nombrarlo.
- **Sentido del fallo:** la ficha acierta en 0.722; la tarjeta usa el sentido leído de los puntos resolutivos
  (1,966 de 2,495 sentencias) y marca **sin verificar** el resto.
- **Perfil del tribunal:** con consultas reescritas como toca en estudio, la familia se encuentra igual, pero el orden
  de los precedentes empeora (nDCG@5 0.266 → 0.145; `20261123-202205_e566e3d-sucio_perfil-tribunal`).
- **Evaluación sin especialistas:** mide si el sistema encuentra precedentes del mismo delito y problema procesal,
  no si un abogado los consideraría útiles.
- **Ventana del LLM:** de una sentencia larga se envían el inicio, el análisis de los agravios y los resolutivos.
- **Datos testados:** nunca se infieren. Un PDF escaneado del proyecto no se incorporó porque no tiene suprimidos los
  datos personales.

## Próximos pasos

1. **Fundamento legal:** el error es de selección, no de invención (126 de 127 artículos fuera del fundamento sí
   están en la sentencia); requiere un modelo mayor o validación con especialistas.
2. **Tribunal de alzada:** evaluar con consultas redactadas por personal de una Sala e integrar la búsqueda en el
   portal del STJ.
3. **Consultas sin acto impugnado:** deducir el acto de la descripción y medirlo en una partición nueva.
4. **Corpus:** ampliarlo con [`descarga_datos/`](descarga_datos/) (una persona resuelve el reCAPTCHA) y volver a
   descargar las sentencias con páginas omitidas.
5. **Validación con especialistas** de la referencia automática.

## Línea de comandos

```bash
python -m copiloto_juridico.cli estado                              # balance del corpus
python -m copiloto_juridico.cli construir-corpus --pdfs carpeta/    # añadir PDF
python -m copiloto_juridico.cli indexar                             # regenerar embeddings (GPU recomendada)
python -m copiloto_juridico.cli demo --ejemplos                     # dejar guardados los ejemplos
python -m copiloto_juridico.evaluacion --help                       # evaluación (ver evaluacion/README.md)
```

**Configuración:** los valores por defecto están en `config.py`, donde cada decisión cita la corrida que la respalda;
se cambian con variables de entorno (`.env.example`) o desde la app. La app guarda cada resultado en
`data/cache/resultados/` (local, fuera de git); si las consultas traen datos de clientes, apágalo con
`COPILOTO_CACHE_RESULTADOS=false`.

## Desarrollo

```bash
pip install -e ".[dev]"
pytest
```

Las pruebas no requieren GPU ni Ollama. El notebook técnico está en [`notebooks/`](notebooks/) y la presentación con
sus notas del orador en [`docs/`](docs/). Historial en [`CHANGELOG.md`](CHANGELOG.md); guía para contribuir en
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Licencia y créditos

Código bajo licencia **MIT** ([`LICENSE`](LICENSE)). Las sentencias son documentos públicos del Supremo Tribunal de
Justicia del Estado de Jalisco. Desarrollo: **Ignacio Vázquez**
([@nachovazquez98](https://github.com/nachovazquez98)). Modelos: Meta Llama 3.1, multilingual-e5-base, spaCy.

## Aviso legal

Herramienta académica de apoyo basada en sentencias públicas. **No constituye asesoría jurídica.** Las fichas las
genera un modelo de lenguaje y pueden contener errores u omisiones: debe verificarse siempre la sentencia original.
