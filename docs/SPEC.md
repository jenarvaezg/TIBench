# Especificación Técnica: TI4-Bench (TI4-Lite v1)

## 1. Stack Tecnológico

- **Runtime & Packaging:** **Python ≥ 3.11** (`requires-python`; desarrollo con la 3.15 fijada en `.python-version`, CI en 3.11 y 3.15) gestionado vía **`uv`** + `pyproject.toml` + `uv.lock`. Los SDKs de proveedores LLM son el extra opcional `llm`.
- **Modelos y Validación:** **Pydantic v2** (`frozen=True` para eventos e inmutabilidad, JSON Schema estricto para *tool calling*).
- **Concurrencia:** `asyncio` + `tenacity`.
- **Adaptadores LLM:** SDKs oficiales (`openai`, `anthropic`, `google-genai`) con telemetría explícita de *prompt caching* y coste.
- **Rating y Estadísticas:** implementación propia de Plackett-Luce (MM por lotes, Hunter 2004) en `tibench.tournament.ratings` para rankings de 4–6 jugadores; no depende de la librería `openskill`.
- **Calidad y Testing:** `pytest`, `pytest-asyncio`, `hypothesis`, `ruff` (CI: GitHub Actions).
- **Visualizador Interactivo:** Aplicación web estática zero-build (`viewer/index.html`) con render **WebGL2 instanciado + WebAssembly** (módulo inline generado por `viewer/build_wasm.py`, modelos 3D en `viewer/models/`) que carga directamente cualquier archivo `.jsonl` y lo reconstruye con un *state engine* JS propio (`viewer/js/state_engine.js`): mapa hexagonal, flotas, planetas, tokens, PV, objetivos, leyes y *riders*, dados de combate, timeline, telemetría LLM y chat diplomático; modo en directo (`&live=1`). Servido en local por `tibench view` (solo `viewer/` y `logs/`, en 127.0.0.1).

---

## 2. Arquitectura del Sistema

El sistema se divide en módulos desacoplados comunicados por eventos inmutables (*Event Sourcing*):

```text
TournamentRunner (Matchmaking, Seeds, Rotación, Plackett-Luce, Costes)
       │
       ▼
MatchOrchestrator (asyncio loop, ventanas paralelas, logging .jsonl)
       │
       ├──► GameEngine (AuthoritativeState, FSM, Validador determinista)
       │       │  ▲
       │       ▼  │ (PlayerView / ActionCommand / ValidationError)
       ├──► AgentHarness (3-Block Prompt Cache, Retry Loop, LLMAdapters)
       │       │  ▲
       │       ▼  │ (Messages / TradeBundles)
       ├──► DiplomacyBus (Canales público/privado, Presupuestos, Vecindad)
       │
       └──► Unified Log (.jsonl) ──► Web Replay Viewer (viewer/index.html)
```

### Invariantes Arquitectónicos

1. **Determinismo total:** Cada partida usa `match_seed: int` para mapa, mazos y dados; además cada tirada (`dice_rolls`) queda persistida en el evento del `.jsonl` para garantizar *replays* bit-a-bit idénticos con verificación de `state_hash`.
2. **Separación de errores:** Los fallos de red/rate-limit se reintentan en `LLMAdapter` sin penalizar `rule_compliance`. Solo los `ValidationError` del motor cuentan contra `rule_compliance` (máx. 3 reintentos -> fallback seguro).
3. **Resúmenes deterministas:** Los resúmenes de fin de ronda para el Bloque Semi-Estático se generan por código desde los eventos (sin LLMs auxiliares).

---

## 3. Reglas Exactas de TI4-Lite v1

### 3.1. Alcance Confirmado

- **Jugadores:** 4 o 6 (configurable; en 4p cada jugador elige **2** Cartas de Estrategia por ronda, regla oficial TI4).
- **Victoria:** Estándar a **10 PV** (inmediata al alcanzarse). Límite máximo de seguridad: **9 rondas** (desempate: PV -> objetivos anotados -> planetas -> Trade Goods -> orden de iniciativa).
- **Tablero:**
  - **6 jugadores:** 37 hexágonos (Mecatol Rex en `(0, 0)` + 3 anillos concéntricos, 6 *Home Systems* equidistantes en el anillo 3).
  - **4 jugadores:** 25 hexágonos simétricos (Mecatol Rex + 2 anillos + 6 hexágonos exteriores con 4 *Home Systems* simétricos y 2 sistemas de alto valor/wormholes).
  - **Anomalías:** *Supernova* (intransitable), *Asteroid Field* (requiere *Antimass Deflectors*), *Nebula* (detiene movimiento al entrar, +1 defensa, mov=1 al salir), *Gravity Rift* (+1 movimiento al salir/atravesar, tirada 1–3 destruye nave).
  - **Wormholes:** Alpha (`α`) y Beta (`β`), crean adyacencia directa entre sistemas del mismo tipo.
  - **Custodians Token (Mecatol Rex):** El primer jugador en aterrizar infantería en Mecatol Rex gasta **6 Influencia**, gana **1 PV inmediato** y desbloquea la **Fase de Agenda**.
- **Unidades y Límites de Plástico (9 tipos base, sin Mechs ni War Suns en v1):**
  - **Flagship** (coste 8, máx 1, Sustain Damage, stats por facción)
  - **Dreadnought** (coste 4, comb 5, mov 1, cap 1, máx 5, Sustain Damage, Bombardment 5×1)
  - **Carrier** (coste 3, comb 9, mov 1, cap 4, máx 4)
  - **Cruiser** (coste 2, comb 7, mov 2, cap 0, máx 8)
  - **Destroyer** (coste 1, comb 9, mov 2, cap 0, máx 8, AFB 9×2)
  - **Fighter** (coste 1 por 2, comb 9, mov 0, máx ∞, requiere capacidad)
  - **Infantry** (coste 1 por 2, comb 8, máx ∞, fuerza terrestre)
  - **PDS** (construcción, máx 6, Planetary Shield, Space Cannon 6×1)
  - **Space Dock** (construcción, máx 3, Production = `recursos_planeta + 2`, soporta 3 Fighters locales)
- **Excluido en v1:** *Prophecy of Kings*, facciones de excepción invasiva, tecnologías de facción, War Sun y Promissory Notes de facción (reservadas para v1.1).

### 3.2. Las 6 Facciones Base

| Facción | Comm | Home System (Res/Inf) | Techs Iniciales | Habilidades en v1 | Flagship |
| --- | :---: | --- | --- | --- | --- |
| **Sol** | 4 | Jord (4/2) | Neural Motivator, Antimass Deflectors | *Orbital Drop* (Comp: 1 Strat Token -> +2 Infantry en planeta propio); *Versatile* (+1 Command Token extra en Status Phase) | *Genesis* (5×2, Mov 1, Cap 12, +1 Inf. en Status) |
| **Hacan** | 6 | Arretze (2/0), Hercant (1/1), Kamdorn (0/1) | Antimass Deflectors, Sarween Tools | *Masters of Trade* (Sec. Trade gratis); *Guild Ships* (comercia sin ser vecino); *Arbiters* (puede intercambiar Action Cards) | *Wrath of Kenara* (7×2, Mov 1, Cap 3; +1 a tirada por 1 TG) |
| **Barony** | 2 | Arc Prime (4/0), Wren Terra (2/1) | Antimass Deflectors, Plasma Scoring | *Munitions Reserves* (inicio ronda combate: 2 TG -> relanza fallos); *Armada* (+2 límite de Fleet Pool) | *Arc Secundus* (5×2, Mov 1, Cap 3, Bombardment 5×3, repara Sustain) |
| **Jol-Nar** | 4 | Jol (1/2), Nar (2/3) | Neural Motivator, Antimass Deflectors, Sarween Tools, Plasma Scoring | *Fragile* (-1 a tiradas de combate); *Brilliant* (en Sec. Tech puede ejecutar Primaria); *Analytical* (ignora 1 prerrequisito en techs de color) | *J.N.S. Hylarim* (6×2, Mov 1, Cap 3; 9–10 generan +2 impactos) |
| **Sardakk** | 3 | Tren'lak (1/0), Quinarra (3/1) | Ninguna | *Unrelenting* (+1 a todas las tiradas de combate) | *C'Morran N'orr* (6×2, Mov 1, Cap 3; +1 adicional a otras naves aliadas en su sistema) |
| **Xxcha** | 4 | Archon Ren (2/3), Archon Tau (1/1) | Graviton Laser System | *Peace Accords* (tras Diplomacy prim/sec, toma 1 planeta adyacente vacío); *Quash* (inicio Agenda: 1 Strat Token -> descarta y revela otra Agenda) | *Loncara Ssodu* (7×2, Mov 1, Cap 3, Space Cannon 5×3 incluyendo adyacentes) |

### 3.3. Árbol Compacto de Tecnologías v1 (12 Tecnologías)

- **Azul (Propulsión):**
  1. `antimass_deflectors` (0): Permite moverse por Asteroid Fields; -1 a Space Cannon contra ti.
  2. `gravity_drive` (1B): +1 movimiento a 1 nave por activación táctica.
- **Rojo (Guerra):**
  3. `plasma_scoring` (0): +1 dado en Bombardment y Space Cannon.
  4. `duranium_armor` (1R): Repara 1 unidad con Sustain Damage tras cada ronda de combate.
- **Amarillo (Cibernética):**
  5. `sarween_tools` (0): -1 al coste total al producir unidades.
  6. `graviton_laser_system` (1Y): Los impactos de Space Cannon deben asignarse a naves no-fighter si hay disponibles.
- **Verde (Biótica):**
  7. `neural_motivator` (0): Roba 2 Action Cards en Status Phase en lugar de 1.
  8. `hyper_metabolism` (1G): Gana 3 Command Tokens en Status Phase en lugar de 2.
- **Mejoras de Unidad (4):**
  9. `carrier_ii` (BB): Mov 2, Cap 6.
  10. `dreadnought_ii` (BBY): Mov 2, inmune a Direct Hit.
  11. `cruiser_ii` (GYR): Combate 6, Mov 3, Cap 1.
  12. `pds_ii` (YR): Space Cannon 5, dispara también a sistemas adyacentes.

### 3.4. Promissory Notes v1 (4 Genéricas por Jugador)

1. `support_for_the_throne`: +1 PV inmediato al tenedor; se devuelve (perdiendo 1 PV) si activa un sistema con unidades del emisor.
2. `ceasefire`: Ventana reactiva al activar el emisor un sistema con unidades del tenedor -> impide mover unidades a ese sistema.
3. `trade_agreement`: Cuando el emisor refresca Commodities, todos pasan al tenedor como Trade Goods y la nota regresa.
4. `political_secret`: Al revelarse una Agenda, el tenedor impide que el emisor vote o juegue cartas en esa agenda.

### 3.5. Catálogo Curado de Cartas

- **8 Cartas de Estrategia:** Leadership (1), Diplomacy (2), Politics (3), Construction (4), Trade (5), Warfare (6), Technology (7), Imperial (8) — todas con Primaria y Secundaria completas.
- **18 Cartas de Acción (30 copias):** *Sabotage* (×4), *Direct Hit* (×4), *Morale Boost* (×2), *Shields Holding* (×2), *Skilled Retreat* (×2), *Flank Speed* (×2), *Unexpected Action* (×2), *Imperial Rider* (×2), *Mining Initiative*, *Focused Research*, *Rise of a Messiah*, *Uprising*, *Signal Jamming*, *Cripple Defenses*, *Parley*, *Public Disgrace*, *Veto*, *Bribery*.
- **10 Objetivos Públicos Fase I (1 PV):** *Corner the Market*, *Develop Weaponry*, *Diversify Research*, *Erect a Monument*, *Expand Borders*, *Found Research Outposts*, *Intimidate Council*, *Lead from the Front*, *Negotiate Trade Routes*, *Sway the Council*.
- **10 Objetivos Públicos Fase II (2 PV):** *Centralize Galactic Trade*, *Conquer the Weak*, *Form Galactic Brain Trust*, *Found a Golden Age*, *Galvanize the People*, *Manipulate Galactic Law*, *Master the Sciences*, *Revolutionize Warfare*, *Subdue the Galaxy*, *Unify the Colonies*.
- **10 Objetivos Secretos (1 PV):**
  - *Action Phase (5):* *Destroy Their Greatest Ship* (Flagship rival), *Spark a Rebellion*, *Make an Example of Their World*, *Turn Their Fleets to Dust*, *Unveil Flagship*.
  - *Status Phase (5):* *Become the Gatekeeper*, *Control the Region*, *Occupy the Seat of the Empire*, *Learn the Secrets of the Cosmos* (naves en 3 sistemas con/adyacentes a anomalías), *Form a Spy Network* (≥5 Action Cards en mano).
- **15 Agendas (7 Leyes + 8 Directivas):**
  - *Leyes:* *Anti-Intellectual Revolution*, *Fleet Regulations*, *Holy Planet of Ixth*, *Minister of Commerce*, *Minister of Peace*, *Enforced Travel Ban* (los agujeros de gusano no conectan sistemas para el movimiento; sustituye a *Publicize Weapon Schematics*, que depende de War Suns, ausentes en TI4-Lite), *Shared Research*.
  - *Directivas:* *Economic Equality*, *Incentive Program*, *Mutiny*, *Seed of an Empire*, *Subsidized Studies*, *Arms Reduction*, *Core Mining*, *Colonial Redistribution*.

---

## 4. Máquina de Estados, Herramientas y Optimización

### ADR-001 — Arquitectura Confirmada: Variante B (Sub-pasos Atómicos + Dominios Legales Exactos + Budget por Turno)

Decisión arquitectónica cerrada para maximizar la fidelidad estratégica a TI4 y eliminar los bloqueos por errores mecánicos sin contaminar el benchmark con heurísticas artificiales:

1. **Motor 100% completo con Event Sourcing puro:** Todas las mecánicas de TI4-Lite v1 —incluyendo los sub-pasos atómicos de la Acción Táctica, las **18 Cartas de Acción** con pila reactiva LIFO (*Sabotage*), las **4 *Promissory Notes* genéricas**, transacciones atómicas (`TradeBundle`), eventos de diplomacia y todas las habilidades de facción/agendas— viven dentro de `GameEngine` y fluyen por `apply_event()` con verificación bit-a-bit por SHA-256.
2. **Descomposición atómica de la Acción Táctica (costuras oficiales de TI4):**
   - `activate_system(system_id)` → ventana reactiva (`Flank Speed`, `Ceasefire`, `Minister of Peace`)
   - `move_ships(moves)` *(auto-omitido si 0 naves alcanzan el sistema)* → *Gravity Rift* → *Space Cannon Offense*
   - **Combate Espacial** → *AFB* → ventana `START_OF_COMBAT_ROUND` (*Morale Boost*, *Skilled Retreat*, Barony *Munitions Reserves*) → tirada → `BEFORE_ASSIGN_HITS` (*Shields Holding*) → asignación de impactos → `ON_SUSTAIN_DAMAGE` (*Direct Hit*) → reparaciones → retirada
   - **Invasión** → `START_OF_INVASION` (*Cripple Defenses*) → `commit_ground_forces(landings)` → `ON_COMMIT_GROUND_FORCES` (*Parley*) → *Custodians* → *Bombardment* → *Space Cannon Defense* → Combate Terrestre
   - `produce_units(builds)` *(auto-omitido si no hay Space Dock propio o recursos)*
   *(Se mantiene también el atajo `tactical_action` compatible para bots/tests si no hay interrupciones reactivas.)*
3. **Dominios legales exactos (`engine.get_legal_domain(decision)`):** El motor precalcula y expone el conjunto legal exacto para cada decisión (sistemas activables con alcance, naves alcanzables por origen, planetas del sistema activo, presupuesto/plástico de producción, opciones cerradas en decisiones finitas), preservando las `tools` estáticas en el Bloque 1 para mantener >75–90% de *Prompt Caching*.
4. **Separación de Tools + Budget por turno (capa de Harness sobre el motor):** En la siguiente fase de diseño del Harness se separarán tools auxiliares de consulta/diplomacia (con *budget* acotado por turno) de las tools terminales que avanzan la FSM.

- **Auto-resolución determinista:** El motor evita llamadas al LLM cuando la asignación de impactos es trivial, una ventana reactiva no tiene candidatos legales, un jugador no puede pagar una secundaria, no tiene votos en Agenda o solo puede pasar turno.
- **Formato `.jsonl` unificado:** Registros tipados (`match_header`, `event`, `message`, `llm_trace`, `round_snapshot`) con `state_hash` SHA-256 en cada evento para auditoría y visualización directa.
- **Prompt Caching (3 bloques):** Estático compartido entre todos los asientos (reglas + tools) / Semi-Estático compartido (resúmenes deterministas de rondas + tablero compacto + log público append-only) / Dinámico (ficha de facción + mano privada + dominio legal exacto + decisión actual).
- **DiplomacyBus:** Máx. 3 mensajes/jugador/ventana (400 chars; `MAX_MESSAGES_PER_WINDOW` en `engine/state_machine.py`), 1 transacción por par de vecinos por turno, ventanas acotadas en Action Phase y Agenda Phase.

---

## 5. Roadmap Actualizado (Visualizador en Fase 1)

1. **Fase 1 — Motor Determinista, Bots Baseline y Visualizador Interactivo:**
   - Catálogo `rules/`, `GameEngine` completo con Event Sourcing `.jsonl` y `replay()`, `RandomBot` y `HeuristicBot`, CLI (`tibench simulate`, `tibench verify-replay`, `tibench view`) y **Visualizador Web Interactivo (`viewer/index.html`)**.
   - *DoD:* 1.000 partidas simuladas (4p y 6p) sin crashes ni bucles, *replay* 100% idéntico por `state_hash`, invariantes con `hypothesis` en verde, `HeuristicBot` vence consistentemente a `RandomBot`, y partidas inspeccionables visualmente paso a paso en el navegador.
2. **Fase 2 — Agent Harness sin Diplomacia:** Adaptadores OpenAI/Anthropic/Google, 3-Block Prompt Caching, `PlayerView`, retry loop con métricas de `Rule Compliance` y `Cache Hit Rate`.
3. **Fase 3 — `DiplomacyBus` y Negociación:** Canales público/privado, presupuestos anti-bucle, transacciones atómicas y evaluador `Deal Reliability` (también visible en el panel de chat del visualizador).
4. **Fase 4 — Tournament Runner y Evaluación:** Ejecución paralela *duplicate bridge*, ratings Plackett-Luce (implementación propia), dashboard comparativo y reportes de benchmark.
