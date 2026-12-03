"""Chat Streamlit para el estimador CAG.

Lanzar desde estimador-cag/:  uv run streamlit run streamlit_app.py
La API key se lee de .env (o del entorno) igual que la API FastAPI.
"""

import asyncio
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict

import streamlit as st

from app.context.examples import ESTIMATION_EXAMPLES
from app.services.llm_service import SYSTEM_INSTRUCTIONS, build_system_prompt, stream_estimation
from app.services.providers import Completion

TRANSCRIPT_INPUT_HEIGHT = 200  # px


@st.cache_resource
def _event_loop() -> asyncio.AbstractEventLoop:
    # Un único loop vivo para toda la app: el cliente del proveedor cacheado guarda
    # conexiones atadas a su loop, y asyncio.run() crearía uno nuevo en cada mensaje.
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def estimate_stream(transcript: str, metrics: dict) -> Iterator[str]:
    """Puente síncrono para st.write_stream: saca cada elemento del generador async en el loop
    de fondo, emite el texto y rellena `metrics` con el Completion final y los tiempos."""
    loop = _event_loop()
    items = stream_estimation(transcript)
    started = time.perf_counter()
    try:
        while True:
            try:
                item = asyncio.run_coroutine_threadsafe(items.__anext__(), loop).result()
            except StopAsyncIteration:
                break
            if isinstance(item, Completion):
                metrics.update(asdict(item))
            else:
                metrics.setdefault("first_token_seconds", time.perf_counter() - started)
                yield item
        metrics["total_seconds"] = time.perf_counter() - started
    finally:
        asyncio.run_coroutine_threadsafe(items.aclose(), loop).result()


def render_metrics(metrics: dict | None) -> None:
    st.subheader(":material/monitoring: Última llamada")
    if not metrics:
        st.caption("Aún no hay llamadas en esta sesión.")
        return
    st.metric("Modelo", metrics.get("model", "—"))
    input_column, output_column = st.columns(2)
    input_column.metric("Tokens de entrada", metrics.get("input_tokens", "—"))
    output_column.metric("Tokens de salida", metrics.get("output_tokens", "—"))
    total_column, first_token_column = st.columns(2)
    total_column.metric("Tiempo de respuesta", f"{metrics['total_seconds']:.1f} s")
    first_token_column.metric("Primer token", f"{metrics['first_token_seconds']:.1f} s")
    cost_column, cache_column = st.columns(2)
    cost = metrics.get("cost_usd")
    cost_column.metric("Coste", "—" if cost is None else f"${cost:.5f}")
    cache_column.metric("Caché", "hit" if metrics.get("cached") else "miss")


st.set_page_config(page_title="Estimador CAG", page_icon="📋")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.last_metrics = None

with st.sidebar:
    st.header("Contexto CAG")
    st.caption("Lo que recibe el modelo en cada llamada, además de tu transcripción.")

    st.subheader(":material/description: System prompt")
    st.code(SYSTEM_INSTRUCTIONS, language=None, wrap_lines=True)

    st.subheader(f":material/library_books: Estimaciones de ejemplo ({len(ESTIMATION_EXAMPLES)})")
    for position, example in enumerate(ESTIMATION_EXAMPLES, start=1):
        with st.expander(f"Ejemplo {position}"):
            st.markdown(f"**Reunión:** {example['meeting_summary']}")
            st.markdown(example["estimation"])

    with st.expander("Prompt completo enviado al modelo"):
        st.code(build_system_prompt(), language="markdown", wrap_lines=True)

    st.divider()
    # Hueco reservado: se rellena al final del script, después de la llamada al LLM,
    # para que muestre la llamada recién hecha y no la anterior.
    metrics_slot = st.container()

st.title("📋 Estimador de proyectos de software")
st.caption("Pega la transcripción de una reunión con el cliente y recibe una estimación de esfuerzo.")

# El historial va en un contenedor por encima del formulario, para que los mensajes nuevos
# aparezcan sobre la caja de texto aunque se pinten después de leerla.
chat_area = st.container()
with chat_area:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

with st.form("transcript_form", clear_on_submit=True):
    transcript = st.text_area(
        "Transcripción de la reunión",
        placeholder="Escribe o pega la transcripción de la reunión…",
        height=TRANSCRIPT_INPUT_HEIGHT,
        key="transcript",
    )
    submitted = st.form_submit_button("Enviar", key="send", icon=":material/send:", type="primary")

if submitted and transcript.strip():
    with chat_area:
        st.session_state.messages.append({"role": "user", "content": transcript})
        with st.chat_message("user"):
            st.markdown(transcript)

        with st.chat_message("assistant"):
            metrics: dict = {}
            try:
                estimation = st.write_stream(estimate_stream(transcript, metrics))
            except Exception as exc:
                st.error(f"Error llamando al LLM: {exc}")
            else:
                st.session_state.messages.append({"role": "assistant", "content": estimation})
                st.session_state.last_metrics = metrics
elif submitted:
    st.warning("Escribe o pega una transcripción antes de enviar.")

with metrics_slot:
    render_metrics(st.session_state.last_metrics)
