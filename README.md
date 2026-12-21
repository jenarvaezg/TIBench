# TI4-Bench (TI4-Lite v1)

Benchmark estratégico multi-agente determinista, reproducible y *headless* basado en *Twilight Imperium 4th Edition* para evaluar LLMs en planificación a largo plazo, razonamiento espacial, gestión económica y diplomacia con información asimétrica.

Ver especificación completa y decisión arquitectónica **ADR-001 (Variant B)** en [docs/SPEC.md](docs/SPEC.md).

## Arquitectura

- **Motor determinista 100% TI4-Lite v1 (`src/tibench/engine/`)**:
  - 4 o 6 jugadores, 6 facciones base (*Sol, Hacan, Barony, Jol-Nar, Sardakk, Xxcha*), 12 tecnologías, 8 cartas de estrategia, 18 cartas de acción con pila reactiva LIFO (*Sabotage* anidado, *Direct Hit*, *Parley*, *Skilled Retreat*, *Flank Speed*, *Public Disgrace*, *Cripple Defenses*, *Veto*, *Bribery*, etc.), 30 objetivos, 15 agendas y 4 *Promissory Notes* (*Support for the Throne*, *Ceasefire*, *Trade Agreement*, *Political Secret*).
  - **Acción Táctica Atómica (Variant B)**: `activate_system` → ventanas reactivas → `move_ships` → *Space Cannon* / Combate Espacial → `commit_ground_forces` (con *auto-landing* en sistemas neutrales de 1 planeta) → Invasión → `produce_units`.
  - **Event Sourcing puro**: cada partida se persiste en `.jsonl` con hash SHA-256 por evento, verificable bit a bit con `verify-replay`.
- **AgentHarness Variant B (`src/tibench/harness/`)**:
  - **16 tools estáticas planas** (4 auxiliares: `inspect_system`, `lookup_rule`, `send_message`, `propose_transaction` con *Turn Budget = 4*; 12 terminales incluyendo `choose_option(OPT_X)` para dominios finitos cerrados, `respond_transaction` con hasta 1 contraoferta y `vote_agenda(outcome, votes)` con agotado automático de planetas).
  - **Prompt Caching en 3 bloques** (Bloque 1 y Bloque 2 compartidos byte a byte entre todos los asientos) y adaptadores para **OpenAI, Anthropic, Google Gemini/Vertex, OpenRouter, Ollama local GPU y Mock determinista**.
- **Evaluación de Diplomacia (`src/tibench/eval/`)**:
  - Calcula `Diplomacy Initiative` y audita promesas no vinculantes (`Deal Reliability`) directamente desde los logs `.jsonl`.
- **TournamentRunner (`src/tibench/tournament/`)**:
  - Rotación *duplicate bridge* (cuadrado latino de asientos y facciones por semilla) con ratings multijugador **Plackett-Luce** (`μ`, `σ`, `ordinal`) y reportes en JSON + Markdown.
- **Visualizador Galáctico 3D Interactivo (`viewer/index.html`) — [Ver Demo 3D en vivo en GitHub Pages](https://jenarvaezg.github.io/TIBench/)**:
  - Motor **WebGL2 Instanced + WebAssembly** con **miniaturas 3D esculpidas de TI4**, **Hangar 3D / cargador `.STL` y `.OBJ`** (global o por facción), seguimiento en directo (`🔴 LIVE`), pestaña **Fichas**, inspector de sistemas, telemetría LLM y **Chat** diplomático sincronizado.

## Inicio Rápido (Python ≥ 3.11 + `uv`; desarrollo con 3.15)

```powershell
# Instalar dependencias (motor, bots, viewer y tests)
uv sync --extra dev
# ...o, para modelos por API/Ollama (SDKs de OpenAI, Anthropic y Google; necesario para `benchmark`/`tournament` con LLMs):
uv sync --extra dev --extra llm

# 1. Simular partida rápida con bots deterministas
uv run python -m tibench.cli simulate --players 6 --seed 42 --bots heuristic --out logs/demo_6p_42.jsonl

# 2. Correr partida con AgentHarness (Ollama local GPU $0, OpenAI, Anthropic, Gemini o Mock)
uv run python -m tibench.cli benchmark --players 4 --seed 42 --max-rounds 4 --default ollama:qwen2.5:7b --out logs/v2_variantb_4x_qwen7b.jsonl

# 3. Verificar determinismo bit-a-bit (SHA-256 en cada evento)
uv run python -m tibench.cli verify-replay logs/v2_variantb_4x_qwen7b.jsonl

# 4. Auditar métricas de diplomacia (Diplomacy Initiative & Deal Reliability)
uv run python -m tibench.cli eval-diplomacy logs/v2_variantb_4x_qwen7b.jsonl

# 5. Ejecutar un torneo Duplicate Bridge con ratings Plackett-Luce
uv run python -m tibench.cli tournament --players 4 --seeds 42,7 --model mock:heuristic --model mock:random --model heuristic --model random --out-dir logs/tournament_demo

# 6. Abrir el visualizador galáctico interactivo (soporta &live=1 para ver en directo).
#    Requiere un checkout del repo (sirve viewer/ y logs/ en 127.0.0.1); --log debe estar dentro de logs/.
uv run python -m tibench.cli view --port 8765 --log logs/v2_variantb_4x_qwen7b.jsonl

# 7. Lint y suite de tests
uv run ruff check src tests
uv run pytest -k "not soak_1000" -v
```

## Estado del Roadmap

- **Fase 1 (Completada):** Motor determinista 100% TI4-Lite v1, Event Sourcing SHA-256, bots y visualizador hexagonal interactivo.
- **Fase 2 (Completada):** `AgentHarness` Variant B (16 tools planas, `choose_option`, `legal_domain`, *Turn Budget = 4*, *Prompt Caching* compartido en 3 bloques, adaptadores multi-proveedor y Ollama nativo `/api/chat`).
- **Fase 3 (Completada):** `DiplomacyBus` (mensajes públicos/privados máx. 3/ventana, transacciones atómicas con hasta 1 contraoferta, vista de chat y tratos en el visualizador, evaluador `Diplomacy Initiative` + `Deal Reliability`).
- **Fase 4 (Completada):** `TournamentRunner` con rotación *duplicate bridge*, ratings multijugador Plackett-Luce y exportación automática a `leaderboard.json` / `leaderboard.md`.
