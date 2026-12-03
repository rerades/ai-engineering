"""Wrapper de proveedores: misma interfaz para OpenAI y Anthropic.

Cada proveedor expone `complete` (llamada normal) y `stream` (fragmentos de texto y, al
final, el Completion con el uso). El resto de la app solo ve Completion.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass

from anthropic import AsyncAnthropic
from anthropic.types import Message
from openai import AsyncOpenAI

from app.config import Settings

OPENAI_TEMPERATURE = 0.2  # estimar es casi determinista
OPENAI_MAX_TOKENS = 1500  # techo de seguridad, no control de longitud
# Claude piensa siempre (thinking adaptativo) y ese pensamiento cuenta contra max_tokens,
# así que el techo es más alto. Sin temperature: los Claude actuales la rechazan.
ANTHROPIC_MAX_TOKENS = 16000


@dataclass(frozen=True)
class Completion:
    text: str
    model: str  # el modelo que realmente sirvió la respuesta
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # solo lo informa OpenRouter (usage.cost)
    cached: bool = False


class OpenAIProvider:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self._model = settings.llm_model

    def _params(self, system_prompt: str, transcript: str) -> dict:
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcript},
            ],
            "temperature": OPENAI_TEMPERATURE,
            "max_tokens": OPENAI_MAX_TOKENS,
        }

    async def complete(self, system_prompt: str, transcript: str) -> Completion:
        response = await self._client.chat.completions.create(**self._params(system_prompt, transcript))
        return Completion(
            text=response.choices[0].message.content,
            model=response.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            cost_usd=getattr(response.usage, "cost", None),
        )

    async def stream(self, system_prompt: str, transcript: str) -> AsyncGenerator[str | Completion]:
        stream = await self._client.chat.completions.create(
            **self._params(system_prompt, transcript), stream=True, stream_options={"include_usage": True}
        )
        parts: list[str] = []
        model, usage = self._model, None
        async for chunk in stream:
            model = chunk.model or model
            usage = chunk.usage or usage  # llega en el último chunk, sin choices
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
                yield chunk.choices[0].delta.content
        if usage is None:
            raise RuntimeError("El proveedor no devolvió el uso (include_usage) en el streaming")
        yield Completion(
            text="".join(parts),
            model=model,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost_usd=getattr(usage, "cost", None),
        )


class AnthropicProvider:
    def __init__(self, settings: Settings) -> None:
        # base_url None = API de Anthropic; https://openrouter.ai/api = OpenRouter
        self._client = AsyncAnthropic(api_key=settings.anthropic_api_key, base_url=settings.anthropic_base_url)
        self._model = settings.llm_model

    def _params(self, system_prompt: str, transcript: str) -> dict:
        return {
            "model": self._model,
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            "system": system_prompt,
            "messages": [{"role": "user", "content": transcript}],
        }

    async def complete(self, system_prompt: str, transcript: str) -> Completion:
        message = await self._client.messages.create(**self._params(system_prompt, transcript))
        return _from_message(message, cost_usd=getattr(message.usage, "cost", None))

    async def stream(self, system_prompt: str, transcript: str) -> AsyncGenerator[str | Completion]:
        cost_usd = None
        async with self._client.messages.stream(**self._params(system_prompt, transcript)) as stream:
            async for event in stream:
                if event.type == "text":
                    yield event.text
                elif event.type == "message_delta":
                    # OpenRouter manda el coste aquí y get_final_message() lo descarta al acumular
                    cost_usd = getattr(event.usage, "cost", None)
            message = await stream.get_final_message()
        yield _from_message(message, cost_usd)


def _from_message(message: Message, cost_usd: float | None) -> Completion:
    if message.stop_reason == "refusal":
        raise RuntimeError(f"El modelo rechazó la petición: {message.stop_details}")
    return Completion(
        text="".join(block.text for block in message.content if block.type == "text"),
        model=message.model,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        cost_usd=cost_usd,
    )


PROVIDERS = {"openai": OpenAIProvider, "anthropic": AnthropicProvider}
