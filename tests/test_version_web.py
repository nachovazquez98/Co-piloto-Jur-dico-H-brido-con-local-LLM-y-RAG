"""Modo público: búsqueda densa exacta, cliente de la API remota (Workers AI) y fichas precalculadas en local."""

import dataclasses
import json

import numpy as np
import pytest

from copiloto_juridico import config, llm
from copiloto_juridico.vectorstore import SentenciasStore

CUENTA = "0123456789abcdef0123456789abcdef"
URL = f"https://api.cloudflare.com/client/v4/accounts/{CUENTA}/ai/v1"


def test_densa_exacta_igual_a_fuerza_bruta():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(50, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    s = SentenciasStore.__new__(SentenciasStore)
    s.emb = emb.astype(np.float16)
    s.chunk_doc = np.array([f"d{i // 5}" for i in range(50)])
    s.chunk_tipo = np.array(["a" if i < 25 else "b" for i in range(50)])
    s.chunk_materia = np.array(["penal"] * 50)
    q = emb[7]
    sims = s.emb.astype(np.float32) @ q
    esperado = {}
    for i in np.flatnonzero(s.chunk_tipo == "b"):
        esperado[s.chunk_doc[i]] = max(esperado.get(s.chunk_doc[i], -1.0), float(sims[i]))
    obtenido = s._densa_exacta(q, ["b"], None)
    assert obtenido.keys() == esperado.keys()
    assert all(abs(obtenido[d] - esperado[d]) < 1e-6 for d in esperado)
    assert next(iter(s._densa_exacta(q, None, ["penal"]))) == "d1"  # el fragmento 7 es de d1: coseno 1
    assert s._densa_exacta(q, ["c"], None) == {}


class _Respuesta:
    def __init__(self, status: int, cuerpo: dict | None = None, lineas: list[str] | None = None):
        self.status_code, self.ok, self._cuerpo, self._lineas = status, status < 400, cuerpo, lineas or []

    def raise_for_status(self):
        if not self.ok:
            raise llm.requests.HTTPError(f"{self.status_code} Error for url: {URL}/chat/completions")

    def json(self):
        if self._cuerpo is None:
            raise ValueError
        return self._cuerpo

    @property
    def text(self):
        return json.dumps(self._cuerpo)

    def iter_lines(self, decode_unicode=True):
        return iter(self._lineas)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _cliente(monkeypatch, respuesta, enviados=None, **kw):
    def post(url, json=None, **_):
        if enviados is not None:
            enviados.append(json)
        return respuesta
    monkeypatch.setattr(llm.requests, "post", post)
    return llm.get_client(config.LLMSettings(provider="openai", base_url=URL, api_key="k", model="m", **kw))


def test_parametros_extra_en_la_peticion(monkeypatch):
    enviados = []
    c = _cliente(monkeypatch, _Respuesta(200, lineas=['data: {"choices":[{"delta":{"content":"listo"}}]}',
                                                      "data: [DONE]"]), enviados,
                 extra_json='{"chat_template_kwargs": {"enable_thinking": false}}')
    assert c.generate("x") == "listo"
    assert enviados[0]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("status,cuerpo,clase,texto", [
    (429, {"errors": [{"code": 3036, "message": "You have used up your daily free allocation of 10,000 neurons"}]},
     llm.CuotaAgotada, "cuota diaria gratuita"),
    (429, {"errors": [{"code": 3040, "message": "Capacity temporarily exceeded, please try again."}]},
     llm.LLMError, "capacidad disponible"),
    (401, {"errors": [{"code": 10000, "message": "Authentication error"}]}, llm.LLMError, "HTTP 401"),
])
def test_errores_de_la_api_sin_la_cuenta(monkeypatch, status, cuerpo, clase, texto):
    c = _cliente(monkeypatch, _Respuesta(status, cuerpo))
    with pytest.raises(clase) as e:
        c.generate("x")
    assert texto in str(e.value) and CUENTA not in str(e.value)


def test_error_de_conexion_sin_la_cuenta(monkeypatch):
    def post(url, **_):
        raise llm.requests.ConnectionError(f"Max retries exceeded with url: {url}")
    monkeypatch.setattr(llm.requests, "post", post)
    c = llm.get_client(config.LLMSettings(provider="openai", base_url=URL, api_key="k", model="m"))
    with pytest.raises(llm.LLMError) as e:
        c.generate("x")
    assert "api.cloudflare.com" in str(e.value) and CUENTA not in str(e.value)


def test_fichas_locales_aceptadas_solo_en_la_version_web(monkeypatch):
    from copiloto_juridico.fichas_precalculadas import version_ficha, versiones_aceptadas

    web = config.LLMSettings(provider="openai", model="gemma", base_url=URL)
    local = dataclasses.replace(web, provider="ollama", model="llama3.1:8b")
    monkeypatch.setattr(config, "FICHAS_MODELO_RESPALDO", "qwen2.5:7b")
    monkeypatch.setattr(config, "FICHAS_MODELO_LOCAL", None)
    assert version_ficha(local) not in versiones_aceptadas(web)
    monkeypatch.setattr(config, "FICHAS_MODELO_LOCAL", "llama3.1:8b")
    aceptadas = versiones_aceptadas(web)
    assert version_ficha(local) in aceptadas
    assert version_ficha(dataclasses.replace(local, model="qwen2.5:7b")) in aceptadas


def test_media_precision_carga_el_modelo_en_float16(monkeypatch):
    import sys
    import types

    from copiloto_juridico import embeddings

    torch = pytest.importorskip("torch")
    recibidos = []

    class Falso:
        def __init__(self, nombre, **kw):
            recibidos.append(kw)

        def half(self):
            return self

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Falso))
    monkeypatch.setattr(config, "EMBEDDING_MEDIA_PRECISION", True)
    embeddings._cargar("modelo", "cpu")
    monkeypatch.setattr(config, "EMBEDDING_MEDIA_PRECISION", False)
    embeddings._cargar("modelo", "cpu")
    assert recibidos[0]["model_kwargs"] == {"dtype": torch.float16} and "model_kwargs" not in recibidos[1]


def test_streaming_sin_charset_se_lee_en_utf8(monkeypatch):
    import io

    r = llm.requests.models.Response()
    r.status_code, r.headers["Content-Type"] = 200, "text/event-stream"  # sin charset, como Workers AI
    r.raw = io.BytesIO('data: {"choices":[{"delta":{"content":"apelación"}}]}\n\ndata: [DONE]\n'.encode("utf-8"))
    r.encoding = llm.requests.utils.get_encoding_from_headers(r.headers)  # lo que hace requests: ISO-8859-1
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: r)
    c = llm.get_client(config.LLMSettings(provider="openai", base_url=URL, api_key="k", model="m"))
    assert c.generate("x") == "apelación"


def test_ampliar_pares_agrega_solo_los_nuevos_con_el_texto_guardado(tmp_path):
    import pandas as pd

    from copiloto_juridico.evaluacion import jueces as J

    path = tmp_path / "pares.csv"
    pd.DataFrame([{"consulta_id": "A001", "consulta": "texto A001", "doc_id": "d1"}]).to_csv(path, index=False)
    n = J.ampliar_pares([("A001", "d1"), ("A001", "d2"), ("A001", "d2"), ("Z999", "d3")], path, log=lambda _m: None)
    pares = pd.read_csv(path, dtype=str)
    assert n == 1 and list(pares["doc_id"]) == ["d1", "d2"] and set(pares["consulta"]) == {"texto A001"}
