"""Modo público (Streamlit Community Cloud): ejemplos ya analizados, sin configuración del modelo a la
vista y con límite de análisis por sesión."""

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
RAIZ = Path(__file__).resolve().parents[1]
DEMO = RAIZ / "data" / "demo"


def test_cada_ejemplo_tiene_su_resultado_guardado():
    from copiloto_juridico.cache_resultados import normalizar
    from copiloto_juridico.ejemplos import EJEMPLOS

    filas = json.loads((DEMO / "ejemplos.json").read_text(encoding="utf-8"))
    assert [f["etiqueta"] for f in filas] == [e.etiqueta for e in EJEMPLOS]
    for f, e in zip(filas, EJEMPLOS):
        with open(DEMO / f["archivo"], "rb") as fh:
            r = pickle.load(fh)["resultado"]
        assert normalizar(r.consulta) == normalizar(e.texto) and r.sintesis and not r.familias_elegidas


def _modelo_en_cache() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from copiloto_juridico import config

        return isinstance(try_to_load_from_cache(config.EMBEDDING_MODEL_NAME, "config.json"), str)
    except Exception:
        return False


def test_modo_privado_por_omision_y_publico_si_se_solicita_o_con_la_credencial(monkeypatch):
    monkeypatch.syspath_prepend(str(RAIZ / "app"))
    monkeypatch.delenv("COPILOTO_MODO_PUBLICO", raising=False)
    import arranque

    assert not arranque.modo_publico({})
    assert arranque.modo_publico({"COPILOTO_LLM_API_KEY": "x"})  # Streamlit Community Cloud
    assert not arranque.modo_publico({"COPILOTO_LLM_API_KEY": "x", "COPILOTO_MODO_PUBLICO": "false"})
    monkeypatch.setenv("COPILOTO_MODO_PUBLICO", "true")
    assert arranque.modo_publico({})
    monkeypatch.setenv("COPILOTO_MODO_PUBLICO", "false")
    assert not arranque.modo_publico({"COPILOTO_LLM_API_KEY": "x"})


# En un proceso aparte: la configuración del modo público se fija al importar app/arranque.py, antes que copiloto_juridico.
SCRIPT = """
import json, sys
from streamlit.testing.v1 import AppTest
from copiloto_juridico.ejemplos import ejemplos_de
at = AppTest.from_file(sys.argv[1], default_timeout=600).run()
s = {"excepcion": bool(at.exception), "campos_barra": [t.label for t in at.sidebar.text_input],
     "aviso": " ".join(i.value for i in at.sidebar.info)}
at.selectbox(key="ejemplo").set_value(ejemplos_de("abogado")[0].etiqueta).run()
at.button[-1].click().run()
s.update(excepcion_ejemplo=bool(at.exception), errores=[e.value for e in at.error],
         subtitulos=[x.value for x in at.subheader], leyenda=" ".join(c.value for c in at.caption),
         chromadb="chromadb" in sys.modules)
at.text_area(key="consulta").set_value("Descripción propia de un caso de robo.").run()
at.button[-1].click().run()
s.update(excepcion_propia=bool(at.exception), avisos=[w.value for w in at.warning])
print(json.dumps(s))
"""


@pytest.mark.skipif(not _modelo_en_cache(), reason="modelo de embeddings no descargado")
def test_modo_publico_ejemplo_guardado_y_limite_por_sesion():
    # Sin modelo de lenguaje alcanzable y sin análisis en vivo permitidos: el ejemplo no debe llamar al LLM.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "COPILOTO_LLM_BASE_URL": "http://127.0.0.1:9/v1",
           "COPILOTO_LLM_API_KEY": "x", "COPILOTO_CONSULTAS_POR_SESION": "0", "COPILOTO_MODO_PUBLICO": "true"}
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(RAIZ / "app" / "Copiloto.py")], capture_output=True,
                       text=True, encoding="utf-8", timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads(r.stdout.strip().splitlines()[-1])
    assert not (s["excepcion"] or s["excepcion_ejemplo"] or s["excepcion_propia"])
    assert s["campos_barra"] == [] and "Modo público" in s["aviso"]  # ni URL ni API key a la vista
    assert s["errores"] == [] and s["subtitulos"] == ["Síntesis", "Precedentes"]
    assert "en un equipo local" in s["leyenda"] and not s["chromadb"]
    assert any("límite de 0 análisis" in a for a in s["avisos"])
