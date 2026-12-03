"""Comprueba la caché exact-match sin llamar a ningún LLM.

Ejecutar desde estimador-cag/:  uv run python -m tests.check_llm_service
"""

import asyncio
import os

os.environ.setdefault("OPENAI_API_KEY", "fake-key-for-checks")

from app.config import get_settings  # noqa: E402
from app.services import llm_service  # noqa: E402
from app.services.providers import Completion  # noqa: E402

FAKE_TEXT_PARTS = ["## Estimación", " de prueba"]


class FakeProvider:
    def __init__(self) -> None:
        self.calls = 0

    def _completion(self) -> Completion:
        return Completion(text="".join(FAKE_TEXT_PARTS), model="fake-model", input_tokens=10, output_tokens=5, cost_usd=0.001)

    async def complete(self, system_prompt: str, transcript: str) -> Completion:
        self.calls += 1
        return self._completion()

    async def stream(self, system_prompt: str, transcript: str):
        self.calls += 1
        for part in FAKE_TEXT_PARTS:
            yield part
        yield self._completion()


async def collect(transcript: str) -> tuple[list, Completion]:
    items = [item async for item in llm_service.stream_estimation(transcript)]
    *texts, completion = items
    assert isinstance(completion, Completion), "el último elemento del stream debe ser el Completion"
    return texts, completion


async def main() -> None:
    provider = FakeProvider()
    llm_service._provider = lambda: provider  # ty: ignore[invalid-assignment]

    first = await llm_service.generate_estimation("transcripción A")
    second = await llm_service.generate_estimation("transcripción A")
    assert provider.calls == 1, "la segunda llamada idéntica no debe llegar al proveedor"
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text
    assert second.cost_usd == 0.0, "un hit de caché no cuesta nada"

    texts, completion = await collect("transcripción A")
    assert provider.calls == 1 and completion.cached, "el streaming reutiliza lo que cacheó la llamada normal"
    assert "".join(texts) == first.text

    texts, completion = await collect("transcripción B")
    assert provider.calls == 2 and not completion.cached
    assert texts == FAKE_TEXT_PARTS, "en un miss el texto llega a trozos"
    assert (await llm_service.generate_estimation("transcripción B")).cached, "la llamada normal reutiliza lo que cacheó el streaming"

    get_settings().llm_model = "otro-modelo"
    assert not (await llm_service.generate_estimation("transcripción A")).cached, "cambiar de modelo es otra clave"
    assert provider.calls == 3

    print("OK: caché exact-match (normal y streaming)")


asyncio.run(main())
