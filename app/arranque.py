"""Arranque de la aplicación (`streamlit run app/Copiloto.py`). Se importa antes que `copiloto_juridico`.

1. Pone `src/` en la ruta de importación: en Streamlit Community Cloud el paquete se usa sin instalar.
2. Pasa al entorno los secretos de Streamlit que empiezan con `COPILOTO_` (`.streamlit/secrets.toml` o *Advanced
   settings* en la nube). Una variable de entorno ya definida prevalece.
3. Elige el modo de ejecución; la funcionalidad es la misma en ambos.
   - Privado (por omisión): la configuración local de `config` (Ollama y ChromaDB); la descripción no sale del equipo.
   - Público (en línea): si se solicita con `COPILOTO_MODO_PUBLICO=true` o si los secretos traen la API key del modelo
     (Streamlit Community Cloud), se aplica además `CONFIG_PUBLICA`. Los secretos llevan la URL de la cuenta de
     Cloudflare y su token; nunca van en el repositorio.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

# Cada valor está justificado en el README y, el de búsqueda y precisión, en el experimento version-web
# (evaluacion/resultados/20261220-225342_c93b0a5_version-web.md).
CONFIG_PUBLICA = {
    "COPILOTO_MODO_PUBLICO": "true",
    "COPILOTO_LLM_PROVIDER": "openai",
    "COPILOTO_LLM_MODEL": "@cf/google/gemma-4-26b-a4b-it",
    "COPILOTO_LLM_EXTRA_JSON": '{"chat_template_kwargs": {"enable_thinking": false}}',
    "COPILOTO_LLM_TIMEOUT": "120",
    "COPILOTO_FICHAS_MODELO_LOCAL": "llama3.1:8b",
    "COPILOTO_BUSQUEDA_DENSA": "numpy",
    "COPILOTO_EMBEDDING_MEDIA_PRECISION": "true",
    "COPILOTO_CACHE_RESULTADOS": "false",
}
VERDADERO = {"1", "true", "si", "sí", "yes"}


def _secretos() -> dict[str, str]:
    try:
        return {k: str(v) for k, v in st.secrets.items() if k.startswith("COPILOTO_")}
    except FileNotFoundError:  # sin secrets.toml
        return {}


def modo_publico(secretos: dict[str, str]) -> bool:
    """Público si se solicita expresamente; si no se indica, cuando los secretos traen la API key del modelo."""
    valor = os.environ.get("COPILOTO_MODO_PUBLICO") or secretos.get("COPILOTO_MODO_PUBLICO", "")
    if valor.strip():
        return valor.strip().lower() in VERDADERO
    return bool(secretos.get("COPILOTO_LLM_API_KEY"))


_SECRETOS = _secretos()
for clave, valor in {**(CONFIG_PUBLICA if modo_publico(_SECRETOS) else {}), **_SECRETOS}.items():
    os.environ.setdefault(clave, valor)
