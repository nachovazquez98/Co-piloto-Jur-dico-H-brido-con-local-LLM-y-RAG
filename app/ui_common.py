"""Estilos compartidos de la interfaz (en la demostración en línea no se cargan la base ni los modelos)."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
:root { --cj-accent: #1f4e79; --cj-ok: #2e7d32; --cj-err: #c62828; --cj-muted: #8a8f98; }
.cj-hero h1 { margin-bottom: 0.1rem; }
.cj-hero p { color: var(--cj-muted); margin-top: 0; }
.cj-steps { border-left: 2px solid rgba(128,128,128,.25); margin: .5rem 0 1rem .6rem; padding-left: 1.1rem; }
.cj-step { position: relative; padding: .35rem 0 .55rem 0; }
.cj-step .dot { position: absolute; left: -1.62rem; top: .55rem; width: .95rem; height: .95rem; border-radius: 50%;
  background: rgba(128,128,128,.35); border: 2px solid transparent; box-sizing: border-box; }
.cj-step .title { font-weight: 600; }
.cj-step .detail { color: var(--cj-muted); font-size: .88rem; margin-top: .1rem; }
.cj-step .desc { color: var(--cj-muted); font-size: .8rem; margin-top: .05rem; line-height: 1.3; }
.cj-step .time { color: var(--cj-muted); font-size: .8rem; margin-left: .4rem; font-weight: 400; }
.cj-step.pending .title { color: var(--cj-muted); font-weight: 500; }
.cj-step.running .dot { background: transparent; border-color: var(--cj-accent); border-top-color: transparent;
  animation: cj-spin .8s linear infinite; }
.cj-step.running .title { color: var(--cj-accent); }
.cj-step.done .dot { background: var(--cj-ok); }
.cj-step.error .dot { background: var(--cj-err); }
.cj-step.error .title { color: var(--cj-err); }
@keyframes cj-spin { to { transform: rotate(360deg); } }
@media (prefers-color-scheme: dark) { :root { --cj-accent: #6fa8dc; } }
.cj-chip { display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .8rem;
  background: rgba(31,78,121,.12); color: var(--cj-accent); margin-right: .3rem; }
.cj-chip.cj-warn { background: rgba(198,40,40,.12); color: var(--cj-err); }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
