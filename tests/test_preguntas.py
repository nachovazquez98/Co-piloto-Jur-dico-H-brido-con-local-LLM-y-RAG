"""Preguntas sobre los precedentes: verificación de citas por reglas y respuestas guardadas (sin LLM)."""

import dataclasses

from copiloto_juridico import config, preguntas
from copiloto_juridico.preguntas import NO_CONSTA, Respuesta, clave, es_no_consta, verificar

TEXTOS = {1: "Por lo anterior, esta Sala estima INFUNDADO el agravio, pues el reconocimiento se practicó con la "
             "presencia del defensor público.",
          2: "Se revoca el auto de vinculación a proceso por insuficiencia de datos de prueba."}


def test_cita_localizada_con_otra_puntuacion_y_acentos():
    r = ("* La Sala desestimó el agravio [P1] «esta sala estima infundado el agravio, pues el reconocimiento se "
         "practico»")
    texto, afirmaciones, verificadas = verificar(r, TEXTOS)
    assert (afirmaciones, verificadas) == (1, 1) and "verificar" not in texto


def test_se_marcan_cita_inventada_precedente_ajeno_y_falta_de_pasaje():
    r = ("* La Sala confirmó la resolución [P1] «se confirma en sus términos la resolución recurrida por el juez»\n"
         "* La Sala revocó el auto [P3] «se revoca el auto de vinculación a proceso»\n"
         "* La Sala revocó el auto de vinculación [P2]\n"
         "* El auto de vinculación se revocó [P2] «se revoca el auto de vinculación a proceso»")
    texto, afirmaciones, verificadas = verificar(r, TEXTOS)
    assert (afirmaciones, verificadas) == (4, 1)
    marcas = [linea for linea in texto.splitlines() if "verificar" in linea]
    assert [m.split("verificar: ")[1] for m in marcas] == [
        "el pasaje citado no se localizó en la sentencia)_", "cita un precedente que no se muestra)_",
        "sin pasaje textual)_"]


def test_no_consta():
    assert es_no_consta(NO_CONSTA) and es_no_consta("No consta en los precedentes.")
    assert not es_no_consta("La Sala no consideró ese punto [P1] «...»")


def test_la_clave_cambia_con_la_pregunta_el_texto_y_el_modelo():
    s = config.LLMSettings(provider="openai", model="m")
    base = clave("¿Qué resolvió la Sala?", [(1, "a"), (2, "b")], TEXTOS, s)
    assert base == clave("  ¿qué resolvió  la Sala? ", [(1, "a"), (2, "b")], TEXTOS, s)
    assert base != clave("¿Qué valoró la Sala?", [(1, "a"), (2, "b")], TEXTOS, s)
    assert base != clave("¿Qué resolvió la Sala?", [(1, "a"), (2, "b")], {**TEXTOS, 2: "otro texto"}, s)
    assert base != clave("¿Qué resolvió la Sala?", [(1, "a"), (2, "b")], TEXTOS, dataclasses.replace(s, model="n"))


def test_respuesta_guardada_se_recupera(tmp_path):
    r = Respuesta("¿Qué resolvió la Sala?", "* Revocó [P2] «...»", False, 1, 0, "m",
                  [{"numero": 2, "documento": "b", "texto": "..."}])
    preguntas.guardar("k", r, tmp_path)
    assert preguntas.buscar_guardada("k", (tmp_path / "no-existe", tmp_path)) == r
    assert preguntas.buscar_guardada("otra", (tmp_path,)) is None


def test_cita_con_puntos_suspensivos_exige_cada_tramo():
    inicio = "* Desestimó el agravio [P1] «esta Sala estima INFUNDADO el agravio … el reconocimiento se practicó "
    ok, malo = inicio + "con la presencia»", inicio + "sin defensor»"
    assert verificar(ok, TEXTOS)[2] == 1 and verificar(malo, TEXTOS)[2] == 0
