"""La interfaz se ejecuta sin errores (Streamlit en modo prueba, sin GPU ni Ollama)."""

import json
from pathlib import Path

import pandas as pd
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "app"


def test_solo_dos_paginas():
    assert sorted(p.name for p in (APP / "pages").glob("*.py")) == ["1_Como_funciona.py"]


def test_como_funciona_sin_resultados_dice_por_medir(tmp_path, monkeypatch):
    import copiloto_juridico.evaluacion.reporte as rep

    monkeypatch.setattr(rep.ultimo_resultado, "__defaults__", (None, tmp_path, None))
    at = st_testing.AppTest.from_file(str(APP / "pages" / "1_Como_funciona.py"), default_timeout=60).run()
    assert not at.exception
    textos = " ".join(m.value for m in at.markdown)
    assert textos.count("Por medir") == 5 and "Agravios" in textos


def test_como_funciona_oculta_diagnosticos(tmp_path, monkeypatch):
    import copiloto_juridico.evaluacion.reporte as rep

    cor = rep.Corrida("recuperacion", parametros={"particion": "prueba"}, borrador=True)
    cor.tabla("Clasificación de la consulta", "d", pd.DataFrame([{"variante": "x", "Hit@3 tipo": 0.5}]))
    cor.tabla("Diagnóstico", "d", pd.DataFrame([{"x": 1}]), diagnostico=True)
    cor.guardar(tmp_path)
    monkeypatch.setattr(rep.ultimo_resultado, "__defaults__", (None, tmp_path, None))
    at = st_testing.AppTest.from_file(str(APP / "pages" / "1_Como_funciona.py"), default_timeout=60).run()
    assert not at.exception and len(at.dataframe) == 1
    assert any("BORRADOR" in c.value for c in at.caption)
    # Un experimento de desarrollo más reciente no reemplaza a la evaluación final
    (tmp_path / "99991231-235959_x_recuperacion.json").write_text(json.dumps({
        "comando": "recuperacion", "fecha": "9999-12-31", "commit": "x", "parametros": {"particion": "desarrollo"},
        "tablas": {}}), encoding="utf-8")
    at = st_testing.AppTest.from_file(str(APP / "pages" / "1_Como_funciona.py"), default_timeout=60).run()
    assert not at.exception and len(at.dataframe) == 1
