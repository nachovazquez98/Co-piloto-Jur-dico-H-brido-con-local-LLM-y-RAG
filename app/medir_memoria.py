"""Memoria del modo público, en un proceso como el de Streamlit Community Cloud (2.7 GB como máximo).

Ejecuta la app en modo público (AppTest) y mide el arranque, un ejemplo guardado y, si se da una descripción, un
análisis en vivo con el modelo remoto (consume cuota). Informa la memoria anónima (la que no se puede liberar) y,
dentro de un cgroup, su pico. Para reproducir las cifras del README, desde una copia limpia del repositorio (sin
data/cache), en un entorno con app/requirements.txt y con el tope de memoria de la nube:

    systemd-run --user --scope -p MemoryMax=2700M -p MemorySwapMax=0 -- \\
        python app/medir_memoria.py "Descripción del caso..."
"""

from __future__ import annotations

import os
import resource
import sys
import threading
import time
from pathlib import Path

APP = Path(__file__).resolve().parent / "Copiloto.py"
PICO_ANONIMA = [0.0]


def _status() -> dict[str, float]:
    with open("/proc/self/status") as f:
        return {l.split(":")[0]: int(l.split()[1]) / 1024 for l in f if l.startswith(("VmRSS", "RssAnon"))}


def _muestreo() -> None:  # pico de memoria anónima: una lectura cada 20 ms
    while True:
        PICO_ANONIMA[0] = max(PICO_ANONIMA[0], _status()["RssAnon"])
        time.sleep(0.02)


def _pico_cgroup() -> str:
    rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    p = Path("/sys/fs/cgroup" + rel) / "memory.peak"
    return f"{int(p.read_text()) / 2**20:,.0f} MB" if p.exists() else "no disponible"


def _informe(etapa: str, inicio: float, at) -> None:
    s = _status()
    print(f"{etapa}: {time.time() - inicio:.1f} s · memoria anónima {s['RssAnon']:,.0f} MB (pico "
          f"{PICO_ANONIMA[0]:,.0f} MB) · pico del cgroup {_pico_cgroup()} · pico del proceso "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MB · excepción {bool(at.exception)}",
          flush=True)


def main() -> None:
    from streamlit.testing.v1 import AppTest

    os.environ.setdefault("COPILOTO_MODO_PUBLICO", "true")  # app/arranque.py aplica la configuración pública

    threading.Thread(target=_muestreo, daemon=True).start()
    texto = sys.argv[1] if len(sys.argv) > 1 else ""
    t = time.time()
    at = AppTest.from_file(str(APP), default_timeout=900).run()
    _informe("arranque (base, BM25, clasificador)", t, at)

    from copiloto_juridico.ejemplos import ejemplos_de  # en la ruta desde app/arranque.py

    t = time.time()
    at.selectbox(key="ejemplo").set_value(ejemplos_de("abogado")[0].etiqueta).run()
    at.button[-1].click().run()
    _informe("ejemplo guardado", t, at)
    if texto:
        t = time.time()
        at.text_area(key="consulta").set_value(texto).run()
        at.button[-1].click().run()
        _informe("análisis en vivo", t, at)
        for e in at.error:
            print("error:", e.value)


if __name__ == "__main__":
    main()
