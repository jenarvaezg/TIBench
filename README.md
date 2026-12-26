# TI4-Bench (TI4-Lite v1)

Benchmark estratégico multi-agente determinista, reproducible y *headless* basado en *Twilight Imperium 4th Edition* para evaluar LLMs en planificación a largo plazo, razonamiento espacial, gestión económica y diplomacia con información asimétrica.

Ver especificación completa y decisión arquitectónica **ADR-001 (Variant B)** en [docs/SPEC.md](docs/SPEC.md).

## Arquitectura

- **Motor determinista 100% TI4-Lite v1 (`src/tibench/engine/`)**:
  - 4 o 6 jugadores, 6 facciones base (*Sol, Hacan, Barony, Jol-Nar, Sardakk, Xxcha*), 12 tecnologías, 8 cartas de estrategia, 18 cartas de acción con pila reactiva LIFO (*Sabotage* anidado, *Direct Hit*, *Parley*, *Skilled Retreat*, *Flank Speed*, *Public Disgrace*, *Cripple Defenses*, *Veto*, *Bribery*, etc.), 30 objetivos, 15 agendas y 4 *Promissory Notes* (*Support for the Throne*, *Ceasefire*, *Trade Agreement*, *Political Secret*).
  - Reglas del motor que se apartan de una lectura literal o la concretan (límite de mano con descarte elegido, límite de 16 *command tokens*, desempates, *Imperial Rider*, asignación de *Bombardment*, capacidad en combate, mapa equilibrado con ambos pares de wormholes, tope de 3 propuestas por ventana, etc.) documentadas en [SPEC §3.6](docs/SPEC.md).
  - **Acción Táctica Atómica (Variant B)**: `activate_system` → ventanas reactivas → `move_ships` → *Space Cannon* / Combate Espacial → `commit_ground_forces` (con *auto-landing* en sistemas neutrales de 1 planeta) → Invasión → `produce_units`.
  - **Event Sourcing puro**: cada partida se persiste en `.jsonl` (esquema 2.0) con hash SHA-256 del estado por evento, una cadena de hashes sobre el sobre completo de cada evento (`chain_hash`) y cada acción aceptada registrada (`action`), verificable con `verify-replay` (y re-simulable con `--resimulate`).
- **AgentHarness Variant B (`src/tibench/harness/`)**:
  - **16 tools estáticas planas** (4 auxiliares: `inspect_system`, `lookup_rule`, `send_message`, `propose_transaction` con *Turn Budget = 4*; 12 terminales incluyendo `choose_option(OPT_X)` para dominios finitos cerrados, `respond_transaction` con hasta 1 contraoferta y `vote_agenda(outcome, votes)` con agotado automático de planetas; `vote_agenda({})` = abstención).
  - **Benchmark justo por defecto:** *scaffolding* `neutral` (mismas opciones legales en orden canónico, sin pistas estratégicas; `--scaffolding assisted` para el modo histórico), ajustes de generación explícitos e iguales por asiento (`max_output_tokens = 4096` en proveedores API) registrados en la cabecera del log, texto de jugadores saneado y citado, prosa nunca ejecutada como jugada (solo un *fallback* estricto de llamada única para modelos sin *tools* nativas) y presupuestos de reintento separados para errores del modelo y de infraestructura. Una única definición de `rule_compliance` ([SPEC §2](docs/SPEC.md)).
  - **Baseline `first-option`** sin LLM (coste 0) como suelo del *leaderboard*: `--default first-option`.
  - **Prompt Caching en 3 bloques** (Bloque 1 y Bloque 2 compartidos byte a byte entre todos los asientos) y adaptadores para **OpenAI, Anthropic, Google Gemini/Vertex, OpenRouter, Ollama local GPU y Mock determinista**.
- **Evaluación de Diplomacia (`src/tibench/eval/`)**:
  - Calcula `Diplomacy Initiative` (tratos justos propuestos/aceptados; los mensajes no puntúan) y audita promesas no vinculantes escritas por el modelo (`Deal Reliability`, con `n` y *n/a* si `n < 5`) directamente desde los logs `.jsonl`. Definiciones en [SPEC §6](docs/SPEC.md).
- **TournamentRunner (`src/tibench/tournament/`)**:
  - Rotación *duplicate bridge* (cuadrado latino de asientos y facciones por semilla) con ratings multijugador **Plackett-Luce** (ajuste MAP con *prior* gaussiano: `μ`, `σ`, `ordinal`), `P(A>B)` por pares, *tiers* de empates estadísticos, modo A/A (`--aa-sanity`), tope de presupuesto duro medido en vivo y reportes en JSON + Markdown + CSV.
- **Servidor MCP (`src/tibench/mcp/`) — modo *open-class* para harnesses externos**:
  - Servidor JSON-RPC 2.0 sin dependencias extra (`tibench mcp`, transporte `stdio` o *Streamable HTTP* multi-asiento `POST /mcp/<facción>` con *long-polling* y reanudación determinista `--resume`) que expone las 16 tools Variant B + tools de sesión (`start_match`, `get_state`, `get_rules`, `get_match_summary`) para que **Claude Code**, **Antigravity** u otros clientes MCP jueguen partidas reales (contra bots o entre sí) con logs esquema 2.0 verificables (`open_class: true`). Ver guía en [docs/MCP.md](docs/MCP.md).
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
#    Asientos mixtos y ajustes de generación (iguales para todos salvo --seat-gen; se registran en la cabecera):
#    --seat sol=anthropic:claude-sonnet-5-5 --seat hacan=first-option --reasoning-effort medium \
#    --max-output-tokens 4096 --temperature 0.2 --seat-gen sol=max_output_tokens=8192 \
#    --scaffolding neutral|assisted (neutral por defecto) --max-retries 3 (intentos del modelo, >= 1)
#    Errores de configuración (facción desconocida o no sentada, spec inválido, SDK no instalado): código 2;
#    partida abortada por fallo de infraestructura del LLM: código 1.

# 3. Verificar el log: seq contigua, state_hash y cadena de hashes en cada evento y GAME_ENDED final.
#    --resimulate re-ejecuta las acciones registradas desde la cabecera (detecta dados reescritos);
#    --allow-partial acepta una partida en curso/truncada; --allow-legacy acepta logs de esquema 1.0.
#    Códigos de salida: 0 OK, 1 fallo/log malformado o incompleto, 2 ruta ilegible, 3 log legacy (1.0).
uv run python -m tibench.cli verify-replay --resimulate logs/v2_variantb_4x_qwen7b.jsonl

# 4. Auditar métricas de diplomacia (Diplomacy Initiative & Deal Reliability)
uv run python -m tibench.cli eval-diplomacy logs/v2_variantb_4x_qwen7b.jsonl

# 5. Ejecutar un torneo Duplicate Bridge con ratings Plackett-Luce
uv run python -m tibench.cli tournament --players 4 --seeds 42,7 --model mock:heuristic --model mock:random --model heuristic --model random --out-dir logs/tournament_demo
#    Sale con código 1 si ninguna partida queda valorada. Comprobación A/A (copias de una política):
uv run python -m tibench.cli tournament --players 4 --seeds 1,2,3 --model mock:heuristic --aa-sanity --out-dir logs/aa_demo

# 6. Abrir el visualizador galáctico interactivo (soporta &live=1 para ver en directo).
#    Requiere un checkout del repo (sirve viewer/ y logs/ en 127.0.0.1); --log debe estar dentro de logs/.
uv run python -m tibench.cli view --port 8765 --log logs/v2_variantb_4x_qwen7b.jsonl

# 7. Lanzar servidor MCP stdio para jugar desde Claude Code o Antigravity (ver docs/MCP.md)
uv run python -m tibench.cli mcp --players 4 --seed 42 --seat sol --opponents heuristic --agent-label mcp:claude-code

# 8. Lint y suite de tests
uv run ruff check src tests
uv run pytest -k "not soak_1000" -v
```

## Demos del visualizador (`viewer/demos/`)

- `demo_6p_v2_diplomacy.jsonl` se regenera con el motor actual (3 HeuristicBot + 3 RandomBot):

  ```bash
  uv run python -m tibench.cli simulate --players 6 --seed 77 --bots split --match-id probe_6p_s77 --out viewer/demos/demo_6p_v2_diplomacy.jsonl
  uv run python viewer/update_manifest.py   # actualiza tamaños y etiquetas legacy de manifest.json
  ```

- `v4_full10vp_diplomacy_4x_qwen7b.jsonl` y `v6_full10vp_4x_qwen3_8b.jsonl` son partidas reales con LLMs (Ollama) que no se pueden regenerar: se conservan como logs **legacy (esquema 1.0)**. El visualizador las carga y las etiqueta como legacy; `verify-replay` las reporta como "legacy schema, not verifiable with this engine" (código 3) salvo con `--allow-legacy`. CI (`tests.yml` y `pages.yml` antes de desplegar) comprueba que las demos con esquema actual verifiquen y re-simulen, y que las legacy se detecten como tales.

## Reglas oficiales de TI4 (desarrollo)

[`tools/rules_rag/`](tools/rules_rag/README.md) busca en las reglas, FAQs y cartas oficiales para contrastar el motor: `tools/rules_rag/ti4 "space cannon"`. Los modelos que juegan no la ven. Origen de los textos en [`SOURCES.md`](tools/rules_rag/SOURCES.md).

## Modelos 3D

`viewer/models/ti4_miniatures.bin` se genera con `viewer/build_models.py` a partir de las mallas OBJ del repositorio [TI4-Online/TI4-TTPG](https://github.com/TI4-Online/TI4-TTPG) (`assets/Models`), fijado al commit `f5750930f0ed3283e15fc891af206eded2ebe739` (el `.bin` del repositorio es idéntico byte a byte a una reconstrucción desde ese commit). Créditos de las mallas a los autores de TI4-TTPG. El `LICENSE` de TI4-TTPG (Unlicense) indica que solo cubre el software y las herramientas, **no** los *art assets*, por lo que aquí no se declara ninguna licencia para las mallas. *Twilight Imperium* es una marca de Fantasy Flight Games.

## Estado del Roadmap

- **Fase 1 (Completada):** Motor determinista 100% TI4-Lite v1, Event Sourcing SHA-256, bots y visualizador hexagonal interactivo.
- **Fase 2 (Completada):** `AgentHarness` Variant B (16 tools planas, `choose_option`, `legal_domain`, *Turn Budget = 4*, *Prompt Caching* compartido en 3 bloques, adaptadores multi-proveedor y Ollama nativo `/api/chat`).
- **Fase 3 (Completada):** `DiplomacyBus` (mensajes públicos/privados máx. 3/ventana, transacciones atómicas con hasta 1 contraoferta, vista de chat y tratos en el visualizador, evaluador `Diplomacy Initiative` + `Deal Reliability`).
- **Fase 4 (Completada):** `TournamentRunner` con rotación *duplicate bridge*, ratings multijugador Plackett-Luce y exportación automática a `leaderboard.json` / `leaderboard.md`.
