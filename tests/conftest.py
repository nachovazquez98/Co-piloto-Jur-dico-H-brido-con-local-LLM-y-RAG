import os

import pytest


@pytest.fixture(autouse=True)
def _entorno_intacto():
    """app/arranque.py fija la configuración del modo de ejecución en os.environ al ejecutar la app en este proceso
    (AppTest); se restaura para que no alcance a las demás pruebas ni a sus subprocesos."""
    previo = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(previo)
