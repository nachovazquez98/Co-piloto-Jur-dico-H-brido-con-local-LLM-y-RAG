"""Arranque de la versión web (rama web, Streamlit Community Cloud). Se importa antes que `copiloto_juridico`.

1. Pone `src/` en la ruta de importación: en Streamlit Community Cloud el paquete se usa sin instalar.
2. Fija la configuración de la versión web como variables de entorno, que `config` lee al importarse. Precedencia:
   variable de entorno ya definida > secreto de Streamlit (`.streamlit/secrets.toml` o Advanced settings en la
   nube) > `CONFIG_WEB`. Los secretos llevan la URL de la cuenta de Cloudflare y su token; nunca van en el repositorio.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

# Cada valor está justificado en el README de esta rama y, el de búsqueda y precisión, en el experimento
# version-web (evaluacion/resultados/20261220-225342_c93b0a5_version-web.md).
CONFIG_WEB = {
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


def _secretos() -> dict[str, str]:
    try:
        return {k: str(v) for k, v in st.secrets.items() if k.startswith("COPILOTO_")}
    except FileNotFoundError:  # sin secrets.toml
        return {}


for clave, valor in {**CONFIG_WEB, **_secretos()}.items():
    os.environ.setdefault(clave, valor)
