"""Clientes de LLM intercambiables.

- `ollama`: modelos locales servidos por Ollama (por defecto `llama3.1:8b`).
- `openai`: cualquier API compatible con OpenAI (`/v1/chat/completions`): OpenAI, Groq,
  OpenRouter, LM Studio, vLLM, llama.cpp server, etc. Basta con cambiar `base_url`,
  `model` y `api_key`.

Para añadir otro proveedor, crea una subclase de `LLMClient` y regístrala en `PROVIDERS`.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Iterator
from urllib.parse import urlsplit

import requests

from .config import LLMSettings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class CuotaAgotada(LLMError):
    """El proveedor rechaza la petición porque se agotó la cuota diaria gratuita (Workers AI: HTTP 429, código 3036)."""


CUOTA_AGOTADA = ("Se ha agotado la cuota diaria gratuita del modelo de lenguaje. Se restablece a las 00:00 UTC (18:00, "
                 "hora del centro de México); entretanto, pueden consultarse los ejemplos ya analizados.")


def _detalle_error(r: requests.Response) -> str:
    """Código y mensaje de error del cuerpo de la respuesta (formato OpenAI `error` o Cloudflare `errors`)."""
    try:
        cuerpo = r.json()
    except ValueError:
        return r.text[:300]
    if isinstance(cuerpo, dict):
        e = cuerpo.get("error") or (cuerpo.get("errors") or [None])[0]
        if isinstance(e, dict):
            return f"{e.get('code', '')} {e.get('message', '')}".strip()
        if e:
            return str(e)[:300]
    return str(cuerpo)[:300]


def _error_http(r: requests.Response) -> LLMError:
    """Error de la API sin su URL (en Workers AI lleva el identificador de la cuenta)."""
    detalle = _detalle_error(r)
    if r.status_code == 429:
        if "3036" in detalle or "daily free allocation" in detalle:
            return CuotaAgotada(CUOTA_AGOTADA)
        return LLMError("El servicio del modelo de lenguaje carece de capacidad disponible en este momento (HTTP 429). "
                        "Se sugiere intentarlo de nuevo en unos minutos.")
    return LLMError(f"El servicio del modelo de lenguaje respondió con el código HTTP {r.status_code}: {detalle}")


class LLMClient:
    def __init__(self, settings: LLMSettings):
        self.settings = settings

    def generate(self, prompt: str, json_mode: bool = False) -> str:
        """Devuelve la respuesta completa (sin alterar mayúsculas ni formato Markdown). Con `json_mode`, el
        servidor restringe la salida a JSON válido (Ollama `format: json`, OpenAI `response_format`)."""
        return "".join(self.stream(prompt, json_mode)).strip()

    def stream(self, prompt: str, json_mode: bool = False) -> Iterator[str]:
        raise NotImplementedError

    def list_models(self) -> list[str]:
        return []

    def health(self) -> tuple[bool, str]:
        raise NotImplementedError


class OllamaClient(LLMClient):
    def _url(self, path: str) -> str:
        return self.settings.base_url.rstrip("/") + path

    def stream(self, prompt: str, json_mode: bool = False) -> Iterator[str]:
        s = self.settings
        payload = {
            "model": s.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "options": {"temperature": s.temperature, "num_predict": s.max_tokens, "num_ctx": s.num_ctx,
                        "seed": s.seed},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            with requests.post(self._url("/api/chat"), json=payload, stream=True, timeout=s.timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise LLMError(chunk["error"])
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except requests.RequestException as e:
            raise LLMError(f"No se pudo conectar con Ollama en {s.base_url}: {e}") from e

    def list_models(self) -> list[str]:
        try:
            r = requests.get(self._url("/api/tags"), timeout=5)
            r.raise_for_status()
            return sorted(m["name"] for m in r.json().get("models", []))
        except requests.RequestException:
            return []

    def health(self) -> tuple[bool, str]:
        models = self.list_models()
        if not models:
            return False, f"Ollama no responde en {self.settings.base_url} (¿ejecutaste `ollama serve`?)"
        if self.settings.model not in models:
            return False, f"El modelo '{self.settings.model}' no está descargado. Ejecuta `ollama pull {self.settings.model}`."
        return True, f"Ollama activo · {self.settings.model}"


class OpenAICompatibleClient(LLMClient):
    def _url(self, path: str) -> str:
        base = self.settings.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        return base + path

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.settings.api_key:
            h["Authorization"] = f"Bearer {self.settings.api_key}"
        return h

    def stream(self, prompt: str, json_mode: bool = False) -> Iterator[str]:
        s = self.settings
        payload = {
            "model": s.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": s.temperature,
            "max_tokens": s.max_tokens,
            "seed": s.seed,
            "stream": True,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if s.extra_json:
            payload.update(json.loads(s.extra_json))
        try:
            with requests.post(self._url("/chat/completions"), json=payload, headers=self._headers(),
                               stream=True, timeout=s.timeout) as r:
                try:
                    r.raise_for_status()
                except requests.HTTPError:
                    raise _error_http(r) from None
                # Los eventos del servidor (text/event-stream) van siempre en UTF-8; sin charset en la cabecera,
                # requests supondría ISO-8859-1 y «apelación» llegaría como «apelaciÃ³n» (así responde Workers AI).
                r.encoding = "utf-8"
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("error") or chunk.get("errors"):
                        raise LLMError("El servicio del modelo de lenguaje devolvió un error: "
                                       f"{chunk.get('error') or chunk['errors']}")
                    choices = chunk.get("choices") or [{}]
                    token = choices[0].get("delta", {}).get("content")
                    if token:
                        yield token
        except requests.RequestException as e:
            # Sin la URL completa ni el texto de la excepción: ambos llevan la ruta con el identificador de la cuenta.
            raise LLMError("No fue posible establecer conexión con el servicio del modelo de lenguaje en "
                           f"{urlsplit(s.base_url).netloc} ({type(e).__name__}).") from e

    def list_models(self) -> list[str]:
        try:
            r = requests.get(self._url("/models"), headers=self._headers(), timeout=10)
            r.raise_for_status()
            return sorted(m["id"] for m in r.json().get("data", []))
        except (requests.RequestException, ValueError, KeyError):
            return []

    def health(self) -> tuple[bool, str]:
        try:
            r = requests.get(self._url("/models"), headers=self._headers(), timeout=10)
        except requests.RequestException:
            return False, f"El servicio del modelo no responde en {urlsplit(self.settings.base_url).netloc}"
        if r.ok:
            return True, f"API activa · {self.settings.model}"
        if r.status_code == 405:  # el servidor no lista modelos por esta ruta (Workers AI)
            return True, f"API configurada · {self.settings.model}"
        return False, f"El servicio del modelo respondió con el código HTTP {r.status_code} (revise la URL y la API key)"


PROVIDERS: dict[str, tuple[str, type[LLMClient]]] = {
    "ollama": ("Ollama (local)", OllamaClient),
    "openai": ("API compatible con OpenAI (remota o local)", OpenAICompatibleClient),
}

class _ConUso:
    """Envuelve la respuesta de `requests` para leer el `usage` del streaming (tokens y, en Workers AI, neuronas)
    sin alterar lo que recibe el cliente."""

    def __init__(self, r, usos: list):
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "usos", usos)

    def __getattr__(self, n):
        return getattr(self.r, n)

    def __setattr__(self, n, v):  # p. ej. r.encoding = "utf-8" del cliente: a la respuesta real
        setattr(self.r, n, v)

    def __enter__(self):
        self.r.__enter__()
        return self

    def __exit__(self, *a):
        return self.r.__exit__(*a)

    def iter_lines(self, decode_unicode=True):
        uso = None
        try:
            for linea in self.r.iter_lines(decode_unicode=decode_unicode):
                if linea and linea.startswith("data:") and '"usage"' in linea:
                    try:
                        uso = json.loads(linea[5:]).get("usage") or uso
                    except ValueError:
                        pass
                yield linea
        finally:  # el cliente deja de leer en [DONE]
            self.usos.append(uso)


@contextmanager
def uso_registrado() -> Iterator[list[dict | None]]:
    """Dentro del bloque, cada llamada del cliente compatible con OpenAI agrega su `usage` (o None) a la lista."""
    usos: list[dict | None] = []
    post = requests.post
    requests.post = lambda *a, **k: _ConUso(post(*a, **k), usos)
    try:
        yield usos
    finally:
        requests.post = post


def digest_modelo(settings: LLMSettings) -> str | None:
    """Digest del modelo servido por Ollama (`/api/tags`): identifica los pesos exactos, no solo el nombre.
    None si el proveedor no es Ollama o no responde (se reporta como "no disponible")."""
    if settings.provider != "ollama":
        return None
    try:
        r = requests.get(settings.base_url.rstrip("/") + "/api/tags", timeout=3)
        r.raise_for_status()
        for m in r.json().get("models", []):
            if settings.model in (m.get("name"), m.get("model")):
                return m.get("digest")
    except (requests.RequestException, ValueError):
        pass
    return None


PROVIDER_DEFAULT_URLS = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
}


def get_client(settings: LLMSettings) -> LLMClient:
    try:
        return PROVIDERS[settings.provider][1](settings)
    except KeyError as e:
        raise LLMError(f"Proveedor de LLM desconocido: {settings.provider}") from e
