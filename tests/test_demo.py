"""La demostración en línea muestra los ejemplos ya analizados sin cargar modelos (Streamlit Community Cloud)."""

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


# En un proceso aparte: así se ve qué módulos carga la demo por sí sola.
SCRIPT = """
import json, sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=120).run()
s = {"excepcion": bool(at.exception), "botones": [b.label for b in at.button]}
at.button[1].click().run()
s.update(excepcion_resultado=bool(at.exception), subtitulos=[x.value for x in at.subheader],
         tarjetas=sum(m.value.startswith("#### Precedente") for m in at.markdown),
         modelos=sorted(m for m in ("torch", "chromadb", "sentence_transformers", "spacy") if m in sys.modules))
at.radio[0].set_value("tribunal").run()
s.update(excepcion_perfil=bool(at.exception), resultado_tras_cambio="resultado" in at.session_state,
         ejemplo_tribunal=at.selectbox[0].value)
print(json.dumps(s))
"""


def test_demo_muestra_un_ejemplo_sin_cargar_modelos():
    from copiloto_juridico.ejemplos import ejemplos_de

    r = subprocess.run([sys.executable, "-c", SCRIPT, str(RAIZ / "app" / "Copiloto.py")], capture_output=True,
                       text=True, encoding="utf-8", timeout=300, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads(r.stdout.strip().splitlines()[-1])
    assert not (s["excepcion"] or s["excepcion_resultado"] or s["excepcion_perfil"])
    assert s["botones"] == ["Otro ejemplo", "Buscar precedentes"]
    assert s["subtitulos"] == ["Síntesis", "Precedentes"] and s["tarjetas"] >= 1
    assert s["modelos"] == []  # ni embeddings, ni base vectorial, ni spaCy
    assert not s["resultado_tras_cambio"] and s["ejemplo_tribunal"] in {e.etiqueta for e in ejemplos_de("tribunal")}
