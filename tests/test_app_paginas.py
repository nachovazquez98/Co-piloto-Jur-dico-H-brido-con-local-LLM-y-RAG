"""La interfaz se ejecuta sin errores (Streamlit en modo prueba, sin GPU ni Ollama)."""

import json
from pathlib import Path

import pandas as pd
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "app"


GUIA, TECNICA = APP / "pages" / "1_Guía_jurídica.py", APP / "pages" / "2_Documentación_técnica.py"


def test_pantalla_principal_y_dos_paginas():
    assert sorted(p.name for p in (APP / "pages").glob("*.py")) == [GUIA.name, TECNICA.name]


def test_guia_juridica_sin_detalle_tecnico():
    at = st_testing.AppTest.from_file(str(GUIA), default_timeout=60).run()
    assert not at.exception
    textos = " ".join(m.value for m in at.markdown)
    assert "Agravios" in textos and "verificar" in textos
    assert not any(t in textos for t in ("embedding", "BM25", "RRF", "ChromaDB", "token"))


def test_documentacion_tecnica_sin_resultados_dice_por_medir(tmp_path, monkeypatch):
    import copiloto_juridico.evaluacion.reporte as rep

    monkeypatch.setattr(rep.ultimo_resultado, "__defaults__", (None, tmp_path, None))
    at = st_testing.AppTest.from_file(str(TECNICA), default_timeout=60).run()
    assert not at.exception
    textos = " ".join(m.value for m in at.markdown)
    assert textos.count("Por medir") == 5 and textos.count("Sin medición guardada") == 3


def test_documentacion_tecnica_oculta_diagnosticos(tmp_path, monkeypatch):
    import copiloto_juridico.evaluacion.reporte as rep

    cor = rep.Corrida("recuperacion", parametros={"particion": "prueba"}, borrador=True)
    cor.tabla("Clasificación de la consulta", "d", pd.DataFrame([{"variante": "x", "Hit@3 tipo": 0.5}]))
    cor.tabla("Diagnóstico", "d", pd.DataFrame([{"x": 1}]), diagnostico=True)
    cor.guardar(tmp_path)
    monkeypatch.setattr(rep.ultimo_resultado, "__defaults__", (None, tmp_path, None))
    at = st_testing.AppTest.from_file(str(TECNICA), default_timeout=60).run()
    assert not at.exception and len(at.dataframe) == 1
    assert any("BORRADOR" in c.value for c in at.caption)
    # Un experimento de desarrollo más reciente no reemplaza a la evaluación final
    (tmp_path / "99991231-235959_x_recuperacion.json").write_text(json.dumps({
        "comando": "recuperacion", "fecha": "9999-12-31", "commit": "x", "parametros": {"particion": "desarrollo"},
        "tablas": {}}), encoding="utf-8")
    at = st_testing.AppTest.from_file(str(TECNICA), default_timeout=60).run()
    assert not at.exception and len(at.dataframe) == 1


def _modelo_en_cache() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from copiloto_juridico import config

        return isinstance(try_to_load_from_cache(config.EMBEDDING_MODEL_NAME, "config.json"), str)
    except Exception:
        return False


@pytest.mark.skipif(not _modelo_en_cache(), reason="modelo de embeddings no descargado")
def test_pantalla_principal_con_resultado():
    from copiloto_juridico.fichas import FichaPenal
    from copiloto_juridico.pipeline import AVISO_SIN_MISMO_TIPO, Precedente, Resultado
    from copiloto_juridico.vectorstore import Candidato

    ficha = FichaPenal.desde_json('{"delitos": "Robo calificado", "resumen": "Se confirma.", "sentido_fallo": '
                                  '"CONFIRMA", "acto_impugnado": "Auto de vinculación a proceso", "identificador": '
                                  '"Toca 32/2025", "agravios": [{"agravio": "Reconocimiento ilegal", "calificacion": '
                                  '"INFUNDADO"}], "fundamento_legal": ["artículo 233", "artículo 161"]}')
    c = Candidato("doc.pdf", "penal", "robo-calificado", "penal/robo-calificado", "2025-01-01", 0.86, 0.0321, "x")
    p = Precedente(1, c, "Filtro estricto", ficha.informe_markdown(["161"]), ficha.campos_markdown(), False,
                   ficha=ficha, articulos_no_encontrados=["161"], sentido_reglas="MODIFICA",
                   verificar=["sentido del fallo: la ficha dice CONFIRMA, los resolutivos dicen MODIFICA"])
    tabla = pd.DataFrame({"tipo": ["penal/familia/robo"], "categoría": ["PENAL · familia: robo"], "score_híbrido": [0.4],
                          "coseno": [0.83], "jaccard": [0.1], "kem": [0.0], "voto_recuperación": [1.0],
                          "concisión": [0.7], "tokens": [1], "penalidad": [1.0]})
    res = Resultado("consulta", "penal/familia/robo", "robo calificado", tabla, "Búsqueda amplia (sin filtro)", [p],
                    "La síntesis.", [{"documento": "x", "tipo": "t", "motivo": "QC_1 relevancia"}], 12.0, "llama3.1:8b",
                    0, AVISO_SIN_MISMO_TIPO, 5)
    at = st_testing.AppTest.from_file(str(APP / "Copiloto.py"), default_timeout=240)
    at.session_state["resultado"] = res
    at.run()
    assert not at.exception
    assert [b.label for b in at.button] == ["Otro ejemplo", "Buscar precedentes"]
    assert [m.label for m in at.multiselect] == ["Delito (opcional): uno o varios"]  # v11.2
    assert any(o.startswith("robo (") for o in at.multiselect[0].options)  # familia con su número de sentencias
    assert not at.tabs  # sin pestañas: un solo desplegable de detalles técnicos
    assert [e.label for e in at.main.expander] == ["Ficha completa", "Detalles técnicos"]
    assert [e.label for e in at.sidebar.expander] == ["Configuración"]
    assert at.metric[0].label == "Sentido del fallo" and at.metric[0].value == "MODIFICA · verificar"
    # «Otro ejemplo» carga al azar un ejemplo distinto del actual y su texto en la consulta.
    from copiloto_juridico.ejemplos import PERFILES, ejemplos_de
    assert at.radio[0].label == "Perfil de usuario" and at.radio[0].value == "abogado"
    assert list(at.radio[0].options) == list(PERFILES.values())
    at.button[0].click().run()
    primero = at.selectbox[0].value
    ej = {e.etiqueta: e.texto for e in ejemplos_de("abogado")}
    assert primero in ej and at.text_area[0].value == ej[primero]
    at.button[0].click().run()
    assert at.selectbox[0].value != primero and at.text_area[0].value == ej[at.selectbox[0].value]
    textos = " ".join(m.value for m in at.markdown)
    assert "Reconocimiento ilegal" in textos and "no encontrado en la sentencia" in textos
    assert any(AVISO_SIN_MISMO_TIPO in w.value for w in at.warning)
    assert not any("Resultado guardado" in c.value for c in at.caption)
    res.familias_elegidas, res.nota_delito = ("homicidio",), "Delito seleccionado: homicidio. El sistema habría buscado en robo."
    at.run()
    assert [i.value for i in at.info] == [res.nota_delito]
    assert any("delitos seleccionados: homicidio" in m.value for m in at.markdown)
    at.session_state["guardado_el"] = "2026-11-13T10:00"  # v11.1: resultado de la caché, una sola línea discreta
    at.run()
    assert [c.value for c in at.caption if "Resultado guardado" in c.value] == ["Resultado guardado el 2026-11-13 10:00"]
    # Con el perfil de tribunal de alzada, sus propios ejemplos; el resultado anterior se descarta.
    at.radio[0].set_value("tribunal").run()
    assert at.text_area[0].value == "" and set(at.selectbox[0].options) - {"Redactar una consulta propia"} == \
        {e.etiqueta for e in ejemplos_de("tribunal")}
    assert "resultado" not in at.session_state
