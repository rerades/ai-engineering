import time
from collections.abc import AsyncGenerator
from dataclasses import replace
from functools import lru_cache

import structlog

from app.config import get_settings
from app.context.examples import ESTIMATION_EXAMPLES
from app.services.providers import PROVIDERS, Completion

SECONDS_TO_MS = 1000

SYSTEM_INSTRUCTIONS = """\
Eres un estimador de proyectos de software con más de 15 años de experiencia.
Recibes la transcripción de una reunión con un cliente y generas una estimación de esfuerzo.

Reglas:
- Básate en las estimaciones previas de referencia: imita su formato y mantén horas coherentes con ellas.
- Desglosa en tareas con horas y coste (tarifa 50 €/h). El total debe ser la suma exacta de las tareas.
- Indica equipo recomendado y duración estimada.
- Si la transcripción no da información suficiente, indica qué supuestos has hecho.
- Responde solo con la estimación, en Markdown y en español."""

log = structlog.get_logger()

# Caché exact-match: (proveedor, modelo, transcripción) -> Completion.
# ponytail: en memoria y sin límite, uno por proceso (FastAPI y Streamlit no la comparten);
# pasar a LRU con tamaño o a Redis si crece o hay que compartirla.
_cache: dict[tuple[str, str, str], Completion] = {}


def build_system_prompt() -> str:
    examples = "\n\n".join(
        f"### Ejemplo {position}\n**Reunión:** {example['meeting_summary']}\n\n{example['estimation']}"
        for position, example in enumerate(ESTIMATION_EXAMPLES, start=1)
    )
    return f"{SYSTEM_INSTRUCTIONS}\n\n## Estimaciones previas de referencia\n\n{examples}"


@lru_cache
def _provider():
    settings = get_settings()
    return PROVIDERS[settings.llm_provider](settings)


def _cache_key(transcript: str) -> tuple[str, str, str]:
    settings = get_settings()
    return (settings.llm_provider, settings.llm_model, transcript)


def _cache_hit(key: tuple[str, str, str]) -> Completion:
    # Los tokens describen la respuesta guardada; el coste es el de esta llamada, que no hizo ninguna.
    return replace(_cache[key], cached=True, cost_usd=0.0)


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * SECONDS_TO_MS)


def _log_call(completion: Completion, started: float, mode: str) -> None:
    log.info(
        "llm_call",
        mode=mode,
        provider=get_settings().llm_provider,
        model=completion.model,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion.cost_usd,
        latency_ms=_elapsed_ms(started),
        cache_hit=completion.cached,
    )


def _log_failure(exc: Exception, started: float, mode: str) -> None:
    settings = get_settings()
    log.error(
        "llm_call_failed",
        mode=mode,
        provider=settings.llm_provider,
        model=settings.llm_model,
        latency_ms=_elapsed_ms(started),
        error=str(exc),
    )


async def generate_estimation(transcript: str) -> Completion:
    started = time.perf_counter()
    key = _cache_key(transcript)
    if key in _cache:
        completion = _cache_hit(key)
    else:
        try:
            completion = await _provider().complete(build_system_prompt(), transcript)
        except Exception as exc:
            _log_failure(exc, started, mode="complete")
            raise
        _cache[key] = completion
    _log_call(completion, started, mode="complete")
    return completion


async def stream_estimation(transcript: str) -> AsyncGenerator[str | Completion]:
    """Emite el texto a trozos y, como último elemento, el Completion con modelo y uso.

    En un hit de caché el texto llega de una vez y no se llama al LLM.
    """
    started = time.perf_counter()
    key = _cache_key(transcript)
    if key in _cache:
        completion = _cache_hit(key)
        yield completion.text
    else:
        try:
            async for item in _provider().stream(build_system_prompt(), transcript):
                if isinstance(item, Completion):
                    completion = item
                else:
                    yield item
        except Exception as exc:
            _log_failure(exc, started, mode="stream")
            raise
        _cache[key] = completion
    _log_call(completion, started, mode="stream")
    yield completion
