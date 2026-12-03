# Estimador CAG

Sesión 2: API de FastAPI que genera estimaciones de proyectos de software a partir de la transcripción de una reunión con el cliente.

Usa **CAG** (Cache-Augmented Generation): las estimaciones previas de `app/context/examples.py` se inyectan en el system prompt de cada llamada y sirven al modelo de referencia, como ejemplos *few-shot*.

```
[system]    → instrucciones + estimaciones previas de referencia
[user]      → transcripción de la reunión
[assistant] → estimación generada
```

## Estructura

| Ruta | Qué contiene |
|---|---|
| `app/main.py` | La app de FastAPI, `GET /health` y el router montado en `/api/v1` |
| `app/config.py` | `Settings` (Pydantic): lee la configuración de `.env` |
| `app/routers/estimations.py` | `POST /api/v1/estimate` y los schemas de entrada y salida |
| `app/services/llm_service.py` | Monta el system prompt con los ejemplos, aplica la caché exact-match y registra cada llamada con structlog |
| `app/services/providers.py` | Wrapper de proveedores: `OpenAIProvider` y `AnthropicProvider` con la misma interfaz (`complete` y `stream`), elegidos con `LLM_PROVIDER` |
| `app/context/examples.py` | Tres estimaciones históricas (ficticias) |
| `streamlit_app.py` | Chat Streamlit que reutiliza `stream_estimation` (mismo system prompt, misma caché) |
| `tests/check_llm_service.py` | Comprueba la caché con un proveedor falso, sin gastar tokens |

## Puesta en marcha

```bash
cp .env.example .env    # pon tu clave de OpenRouter en OPENAI_API_KEY
uv run uvicorn app.main:app --reload
```

La API se llama con el SDK de OpenAI, pero a través de **OpenRouter** (`OPENAI_BASE_URL`). Por eso el modelo lleva el prefijo del proveedor: `openai/gpt-4o-mini`.

```bash
curl -X POST http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{"transcription": "El cliente necesita una landing page con formulario..."}'
```

La respuesta incluye `estimation`, `model`, `provider`, `input_tokens`, `output_tokens`, `cost_usd` (lo que cobra OpenRouter de verdad), `cached` y `created_at`. Swagger está en `/docs`.

### Proveedores: OpenAI y Anthropic

`LLM_PROVIDER` elige el SDK y `LLM_MODEL` el modelo de ese proveedor. Los dos devuelven un `Completion` con el mismo formato (texto, modelo, tokens, coste), así que el router y Streamlit no saben cuál responde.

| Proveedor | `.env` |
|---|---|
| OpenAI vía OpenRouter (por defecto) | `LLM_PROVIDER=openai`, `LLM_MODEL=openai/gpt-4o-mini`, `OPENAI_API_KEY=<clave de OpenRouter>` |
| Anthropic directo | `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-haiku-5-5`, `ANTHROPIC_API_KEY=sk-ant-...` |
| Anthropic vía OpenRouter | Igual que el anterior, pero con `ANTHROPIC_API_KEY=<clave de OpenRouter>` y `ANTHROPIC_BASE_URL=https://openrouter.ai/api` |

Con OpenRouter, la misma clave sirve para los dos proveedores y cambiar de modelo es solo cambiar `LLM_MODEL`. El modelo de Claude recomendado es `claude-haiku-5-5`: en la prueba costó $0.0008 por estimación, frente a $0.031 con `claude-opus-5-5`. La caché distingue por modelo, así que cambiarlo no reutiliza respuestas del anterior.

Con Anthropic no se envía `temperature`, porque los Claude actuales la rechazan. `max_tokens` sube a 16000 porque el pensamiento adaptativo también consume tokens de salida.

### Caché y logs

Una caché exact-match en memoria guarda cada respuesta por `(proveedor, modelo, transcripción)`. Si se repite la misma transcripción, la respuesta sale de la caché sin llamar al LLM, tanto en la API como en el streaming. En ese caso la respuesta lleva `cached: true` y `cost_usd: 0`. La caché vive en cada proceso, así que FastAPI y Streamlit no la comparten y se vacía al reiniciar.

Cada llamada deja una línea de structlog en la consola:

```
[info] llm_call  cache_hit=False cost_usd=0.0002574 input_tokens=944 latency_ms=6180 mode=complete model=openai/gpt-4o-mini output_tokens=193 provider=openai
[info] llm_call  cache_hit=True  cost_usd=0.0 input_tokens=944 latency_ms=0 mode=complete model=openai/gpt-4o-mini output_tokens=193 provider=openai
```

Si la llamada falla, la línea es `llm_call_failed`, con el error y la latencia.

```bash
uv run python -m tests.check_llm_service    # comprueba la caché sin llamar a ningún LLM
```

### Chat Streamlit

```bash
uv run streamlit run streamlit_app.py    # http://localhost:8501, lee la misma .env
```

Pega la transcripción en la caja de texto y pulsa **Enviar**. La estimación se va escribiendo en streaming (`st.write_stream` sobre `stream_estimation`) como mensaje del asistente, y el historial se mantiene mientras dure la sesión (`st.session_state`). La caja de texto va dentro de un `st.form`, así que escribir en ella no relanza la app hasta pulsar Enviar.

El panel lateral enseña el contexto CAG: el system prompt (solo lectura), las estimaciones de ejemplo que se inyectan, el prompt completo tal como se envía y las métricas de la última llamada (modelo, tokens de entrada y salida, tiempo de respuesta y del primer token, coste y si fue hit de caché).

Con `.streamlit/config.toml` (`runOnSave`) y `watchdog`, la app se recarga sola al guardar, también los cambios en `app/`. Los cambios en `.env` sí requieren reiniciar.

| ✓ | Verificación (sesión 03) | Resultado |
|---|---|---|
| ✅ | `streamlit run streamlit_app.py` abre una interfaz de chat | http://localhost:8501 |
| ✅ | Pegar una transcripción devuelve una estimación | Probado con `fixtures/transcripcion-01.md` y `-02.md` |
| ✅ | La conversación persiste (varias preguntas seguidas) | Historial `user, assistant, user, assistant` |
| ✅ | La respuesta llega en streaming | Primer token en ~1 s, respuesta completa en 5–7 s |
| ✅ | La API key sale de `.env`, no del código | `Settings` (pydantic-settings) lee `OPENAI_API_KEY` |

| ✓ | Verificación (sesión 04) | Resultado |
|---|---|---|
| ✅ | `LLM_PROVIDER=openai` responde en `POST /estimate` y en Streamlit | `openai/gpt-4o-mini`, 944 tokens de entrada / 193 de salida, $0.00026 |
| ✅ | `LLM_PROVIDER=anthropic` responde en `POST /estimate` y en Streamlit | `claude-haiku-5-5` vía OpenRouter: 1537 / 1293 tokens, $0.0008 (con `claude-opus-5-5`: 1537 / 1258, $0.031) |
| ✅ | Streaming con los dos proveedores | Primer token: ~1 s con gpt-4o-mini, ~7 s con Opus 5.5 (Haiku 5.5 también probado en streaming) |
| ✅ | La misma transcripción repetida sale de la caché | Segunda llamada con `cached: true`, 0 ms y coste 0, en la API y en Streamlit |
| ✅ | Un log de structlog por llamada | Línea `llm_call` con proveedor, modelo, tokens, coste, latencia y `cache_hit` |
| ✅ | Caja de texto + botón Enviar con historial | Historial `user, assistant, user, assistant` tras dos envíos |

## Checklist de verificación

| | Comprobación | Cómo se ha verificado |
|---|---|---|
| ✅ | El servidor arranca con `uv run uvicorn app.main:app --reload` | El log dice `Application startup complete`, sin errores |
| ✅ | Las API keys salen de `.env` y nunca aparecen en el código | `git grep` y `git log -p` no encuentran ninguna clave. El código solo lee `settings.openai_api_key` |
| ✅ | `GET /health` responde 200 | `{"status": "ok", "environment": "development", "provider": "openai"}` |
| ✅ | `POST /api/v1/estimate` recibe una transcripción y devuelve una estimación | 200 con la transcripción del enunciado (abajo). Si la transcripción va vacía, 422 |
| ✅ | La estimación se inspira en los ejemplos inyectados | Comparación con y sin ejemplos (abajo) |
| ✅ | Swagger accesible en `/docs` | 200 |
| ✅ | `.env` está en `.gitignore` | `git check-ignore` lo confirma y no aparece en ningún commit |

## Resultado con la transcripción del enunciado

> En la reunión con el equipo de marketing, el cliente explicó que necesita una landing page con formulario de contacto, integración con su CRM actual (HubSpot), y una sección de blog con editor WYSIWYG. El plazo ideal sería tenerlo listo en 4 semanas. El diseño ya existe en Figma.

```json
{
  "model": "openai/gpt-4o-mini",
  "provider": "openai",
  "input_tokens": 944,
  "output_tokens": 193,
  "cost_usd": 0.0002574
}
```

## Comparación: con y sin ejemplos

Misma transcripción, mismas instrucciones, mismo modelo y misma temperatura. La única diferencia es si el system prompt lleva los ejemplos del paso 3.

### Con ejemplos (CAG)

```markdown
## Estimación: Landing Page con Formulario de Contacto e Integración CRM

### Desglose de tareas:
1. Revisión y adaptación del diseño de Figma: 15 horas (750 €)
2. Desarrollo de la landing page (HTML/CSS/JavaScript): 30 horas (1.500 €)
3. Implementación del formulario de contacto y validaciones: 20 horas (1.000 €)
4. Integración con HubSpot (API): 25 horas (1.250 €)
5. Desarrollo de la sección de blog con editor WYSIWYG: 40 horas (2.000 €)
6. Testing y QA: 20 horas (1.000 €)

**Total estimado: 150 horas (7.500 €)**
**Equipo recomendado: 1 desarrollador frontend + 1 desarrollador backend + 1 diseñador UX (part-time)**
**Duración estimada: 4 semanas**
```

### Sin ejemplos

```markdown
# Estimación de Esfuerzo para Landing Page

## Desglose de Tareas
1. Revisión del diseño en Figma — 4 h (200 €)
2. Desarrollo de la Landing Page — 16 h (800 €)
3. Implementación del formulario de contacto — 8 h (400 €)
4. Integración con HubSpot (CRM) — 12 h (600 €)
5. Desarrollo de la sección de blog con editor WYSIWYG — 20 h (1000 €)
6. Pruebas y ajustes finales — 8 h (400 €)
7. Documentación y entrega — 4 h (200 €)

## Resumen de Costes
- Total Horas: 72
- Total Coste: 3600 €
```

*(La salida sin ejemplos está condensada: el modelo puso horas y coste en líneas separadas.)*

| | Con ejemplos | Sin ejemplos |
|---|---|---|
| Formato de los ejemplos | Igual, con los 5 encabezados | Distinto, con 0 de los 5 encabezados |
| Total | **150 h (7.500 €)** | **72 h (3.600 €)** |
| Equipo y duración | Sí | No, aunque las instrucciones lo piden |
| Testing | 20 h (los ejemplos tienen 25 h) | 8 h |

**Conclusión:** los ejemplos no solo dan el formato, también la **escala**. Sin ellos, el modelo estima menos de la mitad de horas. Con ellos, el total se mueve en el mismo rango que las estimaciones históricas.

**Limitaciones observadas:**
- Recomienda un diseñador UX aunque el diseño ya existe en Figma.
- Construye el editor del blog desde cero en lugar de integrar uno existente.

Se podría corregir añadiendo ejemplos con diseño previo o afinando las reglas del system prompt.
