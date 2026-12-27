# Especificación Técnica: TI4-Bench (TI4-Lite v1)

## 1. Stack Tecnológico

- **Runtime & Packaging:** **Python ≥ 3.11** (`requires-python`; desarrollo con la 3.15 fijada en `.python-version`, CI en 3.11 y 3.15) gestionado vía **`uv`** + `pyproject.toml` + `uv.lock`. Los SDKs de proveedores LLM son el extra opcional `llm`.
- **Modelos y Validación:** **Pydantic v2** (`frozen=True` para eventos e inmutabilidad, JSON Schema estricto para *tool calling*).
- **Concurrencia:** `asyncio` + `tenacity`.
- **Adaptadores LLM:** SDKs oficiales (`openai`, `anthropic`, `google-genai`) con telemetría explícita de *prompt caching* y coste.
- **Rating y Estadísticas:** implementación propia de Plackett-Luce en `tibench.tournament.ratings` (sin dependencia de `openskill`): ajuste por lotes *MAP* exacto (Newton amortiguado) de las log-fuerzas `θ` con *prior* gaussiano independiente `θ ~ N(0, 1/0.05)`, incertidumbre de Laplace (inversa del Hessiano negativo en el MAP), `μ = 25 + 4·θ`, `σ = 4·SE`, `ordinal = μ − 3σ`. La covarianza completa da `P(A > B)` por pares y los *tiers* de empates estadísticos (ver §6).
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
2. **Separación de errores y definición única de `rule_compliance`:** `rule_compliance = legales / (legales + ilegales)` (`tibench.harness.metrics.compliance_from_counts`, usada tanto por el harness como por `eval.match_analytics` vía `trace_compliance`; cada `llm_trace` lleva el campo explícito `compliance` = `"legal"` / `"illegal"` / `null`).
   - **Legal:** respuesta del modelo cuya acción de juego (tool terminal, `choose_option`, o tool auxiliar con efecto `send_message` / `propose_transaction`) acepta el motor.
   - **Ilegal:** respuesta rechazada por validación: `ValidationError` del motor o la pre-validación del harness que la refleja (sin tool call, tool desconocida o no permitida, JSON/esquema mal formado, `option_id` inválido, presupuesto agotado, objetivo inválido), incluidos los *tool calls* imparseables que rechaza el proveedor (`ModelOutputError`, p. ej. Ollama HTTP 500 «error parsing tool call»).
   - **No son muestra:** consultas de solo lectura con éxito (`inspect_system`, `lookup_rule`), salidas truncadas (`OUTPUT_TRUNCATED`, nunca se ejecutan), rechazos del proveedor (`MODEL_REFUSAL`: `stop_reason`/`finish_reason` `refusal`, `content_filter`, `safety`…; se cuentan en `refusals`), errores de infraestructura y jugadas del fallback seguro. Sin muestras → `null` (bots locales: siempre `null`).
   - **Dos presupuestos independientes por decisión:** fallos del modelo (ilegal, truncado, rechazo) hasta `max_retries` intentos (≥ 1, por defecto 3) → fallback seguro; fallos de infraestructura (red, 5xx, 429 tras el *backoff* del adaptador) con un contador aparte hasta `max_infra_retries` (por defecto 3) → `HarnessInfraError` (no se juega ningún movimiento). Un error de red nunca consume intentos del modelo ni viceversa. Los adaptadores respetan `retry-after` / `retry-after-ms` (tope 120 s) y dan a los 429 un presupuesto mayor (6 intentos, espera 5–90 s) que al resto de errores transitorios (4).
3. **Resúmenes deterministas:** Los resúmenes de fin de ronda para el Bloque Semi-Estático se generan por código desde los eventos (sin LLMs auxiliares).

---

## 3. Rulesets y Reglas de TI4-Bench

### 3.0. Niveles de Complejidad (Rulesets)

La complejidad de las reglas se configura mediante un **ruleset** cerrado e inmutable (`engine_config.ruleset` en `match_header`, `--ruleset` en CLI/MCP). No se permiten combinaciones arbitrarias de flags sueltos para que los ratings Plackett-Luce sean comparables (nunca se mezclan rulesets en un mismo torneo/ajuste). Los logs sin el campo `engine_config.ruleset` se interpretan como `lite-1`.

| Ruleset | Contenido y mecánicas | Estado |
| --- | --- | --- |
| `lite-1` | TI4-Lite v1 base (6 facciones, 18 cartas de acción / 30 copias, 10 secretos, 15 agendas, 12 techs, 4 notas genéricas) | **Por defecto** (implementado) |
| `lite-2` | `lite-1` + contenido de alto retorno sobre mecánicas ya existentes: +9 secretos (19 total, #24), +7 *riders* (#25), +10 cartas de acción sobre ventanas existentes (35 cartas / 47 copias, #26), +10 agendas (25 total: 12 leyes y 13 directivas, #27) y pool de 8 facciones con **Winnu** y **Mentak** + sorteo equilibrado por semillas en torneo (#28) | **Implementado** |
| `lite-3` | `lite-2` + asimetría completa de TI4 base: **9 facciones** (+**Muaat** con War Sun), **43 tecnologías** (16 de color + 9 mejoras genéricas + 18 de facción), **9 notas promisorias de facción**, **20 secretos** (+*Adapt New Strategies*), **26 agendas** (+*Publicize Weapon Schematics*) y estadísticas base asimétricas por facción (#29) | **Implementado** |
| `base` | TI4 base completo (#30) | Roadmap |
| `pok` | `base` + *Prophecy of Kings* (#31) | Roadmap |
| `te` | `base` + PoK + *Thunder's Edge* (#32) | Roadmap |
| `twilights_fall` | Modo independiente *Twilight's Fall* (no comparable con los demás, #32) | Roadmap |

El resto de la §3 detalla la especificación exacta de **`lite-1`** (base sobre la que se construyen los presets superiores).

### 3.1. Alcance Confirmado (`lite-1`)

- **Jugadores:** 4 o 6 (configurable; en 4p cada jugador elige **2** Cartas de Estrategia por ronda, regla oficial TI4).
- **Victoria:** Estándar a **10 PV** (inmediata al alcanzarse). Límite máximo de seguridad: **9 rondas**. Clasificación final en todos los finales (límite de rondas, objetivos públicos agotados, y el resto de puestos cuando alguien llega a 10 PV): PV -> objetivos anotados -> planetas controlados -> Trade Goods -> menor iniciativa de las cartas de estrategia que tenga -> orden horario desde el Speaker. Si varios jugadores alcanzan 10 PV a la vez, gana el de menor iniciativa (LRR 98.7).
- **Tablero:**
  - **6 jugadores:** 37 hexágonos (Mecatol Rex en `(0, 0)` + 3 anillos concéntricos, 6 *Home Systems* equidistantes en el anillo 3).
  - **4 jugadores:** 25 hexágonos (Mecatol Rex + 2 anillos + 6 hexágonos del anillo 3): 4 *Home Systems* en posiciones simétricas del anillo 3 (índices 1, 5, 10, 14) y 2 sistemas exteriores extra (índices 3 y 12) que reciben 2 de las 4 fichas azules de mayor valor sin wormhole.
  - **Generación equilibrada:** las fichas se colocan y después se optimizan con intercambios deterministas (semilla) que minimizan la diferencia de recursos+influencia entre las porciones de cada jugador (anillos ponderados 1 / 0,5 / 0,25) y prohíben *Supernovas* adyacentes a un *Home System*. Los dos pares de wormholes (α y β) están siempre presentes, así que ningún wormhole queda huérfano.
  - **Anomalías:** *Supernova* (intransitable), *Asteroid Field* (requiere *Antimass Deflectors*), *Nebula* (detiene movimiento al entrar, +1 defensa; una nave que sale tiene movimiento 1, al que sí se suman bonificaciones como *Gravity Drive* o *Flank Speed*, LRR 59.2), *Gravity Rift* (+1 movimiento al salir/atravesar, tirada 1–3 destruye nave; también se tira al retirarse de un Gravity Rift, por cada nave no-fighter).
  - **Wormholes:** Alpha (`α`) y Beta (`β`), crean adyacencia directa entre sistemas del mismo tipo. *Enforced Travel Ban* solo anula esa adyacencia para el movimiento (y retiradas); vecindad, habilidades y objetivos la siguen viendo.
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
| **Hacan** | 6 | Arretze (2/0), Hercant (1/1), Kamdorn (0/1) | Antimass Deflectors, Sarween Tools | *Masters of Trade* (Sec. Trade gratis); *Guild Ships* (comercia sin ser vecino); *Arbiters* (puede intercambiar Action Cards) | *Wrath of Kenara* (7×2, Mov 1, Cap 3; al inicio de cada ronda fija un presupuesto de TG; durante la tirada, cada dado fallado que acertaría con +1 gasta 1 TG del presupuesto) |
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
2. `ceasefire`: Ventana reactiva al activar el emisor un sistema con unidades del tenedor -> impide mover unidades a ese sistema. Igual que *Minister of Peace*, solo bloquea el movimiento: el resto de la acción táctica (Space Cannon, combate con las unidades ya presentes, invasión, producción) sigue.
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

### 3.6. Aclaraciones normativas del motor

- **Límite de mano (7 Action Cards):** se comprueba tras cualquier robo o intercambio. Si un jugador supera 7, recibe una decisión `discard_action_cards` (contexto `hand`, `excess`) y elige qué cartas descarta; tiene prioridad sobre cualquier otra decisión.
- **Límite de 16 Command Tokens** (pools + tablero): toda ganancia (Status, Leadership, Versatile, Hyper Metabolism) se recorta al espacio libre; Leadership rechaza tokens extra que no caben; Diplomacy, Shared Research, Signal Jamming o las estructuras con token no colocan token si el dueño no tiene ninguno en refuerzos.
- **Warfare (primaria):** el token retirado va al pool que elija el jugador (`gain_pool`, por defecto `tactic`) y después puede redistribuir (`redistribute` = `{tactic, fleet, strategy}`, mismo total; Fleet Pool ≤ 4 con *Fleet Regulations* y nunca menor que su flota más grande en el tablero).
- **Politics (primaria):** se resuelve en un paso; quien tiene la carta sin agotar ve en su vista (`you.politics_agenda_preview`) las 2 agendas superiores antes de elegir `agenda_order`.
- **Mazo de agendas:** cuando se agota se baraja (RNG con semilla) el descarte (las agendas que no son leyes en juego); cada Fase de Agenda resuelve 2 agendas.
- **Imperial Rider:** se juega en una ventana `after_agenda_revealed`, tras la ventana *when* y antes de las votaciones (LRR 8.22). Quien lo juega no vota esa agenda (si lo sabotean, conserva su voto). El PV se otorga al final de la resolución, después de los efectos.
- **Transacciones:** al proponer solo se valida lo que el proponente ofrece (con sus recursos privados) y la parte pública de lo que pide; las cartas y notas ocultas del destinatario solo se comprueban al aceptar. El contexto de respuesta trae `can_accept`. Máximo **3 propuestas por jugador y ventana de negociación**. Las notas no vinculantes y los mensajes se limitan a 400 caracteres y se limpian de caracteres de control; `note_origin` distingue `model` de `harness_template`.
- **Pagos de objetivos:** un pago explícito tiene que ser exacto: solo planetas propios y preparados, solo el tipo de gasto necesario, sin pagar de más con TG y sin planetas sobrantes; si no, `INVALID_SPEND`.
- **Capacidad en combate:** el exceso de fighters o infantería en el espacio no se retira durante las rondas de combate espacial (LRR 16.3); al terminar el combate se retira de forma determinista, primero infantería y después fighters.
- **Direct Hit:** solo puede apuntar a naves que hayan usado Sustain Damage en esa ronda y sigan vivas.
- **Bombardment:** cada unidad bombardea un único planeta (LRR 15.1). La asignación es determinista: las unidades, de mejor valor a peor, se reparten por turnos entre los planetas bombardeables en el orden de desembarco. El dado extra de *Plasma Scoring* se tira una sola vez.
- **Skilled Retreat:** el combate termina en empate (sin ganador). Si se retira el defensor, el atacante sigue con la invasión.
- **Custodians:** no se puede desembarcar en Mecatol Rex sin 6 de influencia disponible; el dominio legal solo ofrece planetas en los que se puede desembarcar.
- **Secundarias:** al resolver cada secundaria se descartan automáticamente (`auto_skipped`) las que ya no puede usar nadie de la cola.
- **Minister of Commerce:** cuando el elegido rellena sus Commodities gana 1 TG por cada vecino.
- **Asimetría de Sol:** con bots heurísticos idénticos Sol gana bastante más que el resto (≈54–58 % en 4p; en 6p Sol ≈33 % y Jol-Nar ≈39 %, frente al 16,7 % esperado). Con LLMs en el torneo de 5 semillas (`docs/BENCHMARK_RESULTS_2026_12_25_5SEEDS.md`), Sol gana un **28 %** frente al 25 % esperado. La causa es la propia facción (*Versatile*, *Neural Motivator*, Jord 4/2), no un fallo del motor; se acepta, se controla mediante la rotación *duplicate bridge* y se diluye aún más en `lite-2` con el pool de 8 facciones.
- **Ampliaciones normativas de `lite-2`:**
  - **Pool de facciones (8):** añade **Winnu** (*Winnu* 3/4, 3 Comm, tech inicial fijada en `sarween_tools` para setup determinista sin elección previa, *Blood Ties*: Custodians gratis, *Reclamation*: +1 PDS y +1 Space Dock al conquistar Mecatol en acción táctica, flagship *Salai Sai Corian*: 7×N naves rivales no-Fighter) y **Mentak** (*Moll Primus* 4/1, 2 Comm, `sarween_tools` + `plasma_scoring`, *Ambush*: hasta 2 Cruisers/Destroyers tiran 1 dado al inicio del combate espacial, *Pillage*: al ganar TG o cerrar transacción un vecino con ≥3 TG, Mentak toma 1 TG automáticamente sin abrir ventana reactiva, flagship *Fourth Moon*: bloquea Sustain Damage rival en su sistema durante toda la ronda). En `lite-2` el torneo sortea `P` facciones por semilla equilibrando exposición en todo el pool y rotando todos los modelos por esas facciones (*duplicate bridge*).
  - **Secretos (19):** añade 9 objetivos secretos de Status Phase (*Cut Supply Lines*, *Establish a Perimeter*, *Forge an Alliance*, *Fuel the War Machine*, *Gather a Mighty Fleet*, *Master the Laws of Physics*, *Mine Rare Metals*, *Monopolize Production*, *Threaten Enemies*). Nota: *Master the Laws of Physics* conserva su regla oficial (4 tecnologías del mismo color), por lo que será plenamente alcanzable cuando el árbol de tecnologías crezca en `lite-3`/`base`.
  - **Cartas de acción (35 distintas / 47 copias):** generaliza los *riders* (1 copia de cada uno de los 8 *riders* base) y añade 10 cartas sobre ventanas existentes (*Economic Initiative*, *Industrial Initiative*, *Lucky Shot*, *Repeal Law*, *Emergency Repairs* en inicio de ronda espacial, *Bunker*, *Disable*, *Fire Team* en `START_OF_INVASION` repitiendo fallos de ronda 1, *Maneuvering Jets* ×2 contra Space Cannon Offense, *Distinguished Councilor* en `AFTER_SPEAKER_VOTES`).
  - **Agendas (25):** añade 5 leyes (*Conventions of War*, *Executive Sanctions* — baja el límite de mano a 3 —, *Minister of Exploration*, *Minister of Policy*, *Regulated Conscription*) y 5 directivas (*Archived Secret*, *Compensated Disarmament*, *Public Execution*, *Swords to Plowshares*, *Unconventional Measures*). El rebarajado del mazo de agendas respeta estrictamente el catálogo del ruleset activo.
- **Ampliaciones normativas de `lite-3`:**
  - **Pool de facciones (9) y War Sun:** añade **The Embers of Muaat** (*Muaat* 4/1, 4 Comm, `plasma_scoring`, *Star Forge* — 1 Strat Token → 2 Fighters o 1 Destroyer en sistema con War Sun —, *Gashlai Physiology* — transita Supernovas —, flagship *The Inferno* — 1 Strat Token → 1 Cruiser en su sistema —, comienza con 1 *Prototype War Sun I* sin necesidad de tecnología War Sun). Activa las unidades base asimétricas de facción solo en `lite-3`+ (Sol Carrier I Cap 6, Sol Infantry I Combate 7, Sardakk Dreadnought I Bombardment 4×2, Muaat Prototype War Sun I Coste 12 / Combate 3×3 / Mov 1 / Cap 6 / Sustain / Bomb 3×3 / anula Planetary Shield).
  - **Árbol completo de tecnologías (43):** completa las 16 tecnologías base de color (añadiendo *Fleet Logistics*, *Light/Wave Deflector*, *Dacxive Animators*, *X-89 Bacterial Weapon*, *Magen Defense Grid*, *Assault Cannon*, *Transit Diodes* e *Integrated Economy*, con prerrequisitos oficiales base en `lite-3` como `duranium_armor` RR y `hyper_metabolism` GG, manteniendo intactos los compactos de `lite-1`/`lite-2`), añade las 5 mejoras genéricas restantes (*Fighter II*, *Infantry II*, *Destroyer II*, *Space Dock II*, *War Sun*) y las **18 tecnologías de facción** (2 por cada una de las 9 facciones jugables).
  - **Notas promisorias de facción (9):** añade 1 nota de facción por jugador (*Military Support*, *Trade Convoys*, *War Funding*, *Research Agreement*, *Tekklar Legion*, *Political Favor*, *Acquiescence*, *Promise of Protection*, *Fires of the Gashlai*) junto al área de juego boca arriba (`play_area_promissory_notes`, revocable al activar un sistema con unidades del emisor).
  - **Objetivo secreto y agenda (20 secretos, 26 agendas):** completa 20/20 objetivos secretos base con *Adapt New Strategies* («Own 2 faction technologies») y añade la ley *Publicize Weapon Schematics* (For: elimina prerrequisitos de *War Sun* si alguien la posee y quita Sustain Damage a todos los War Sun).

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
- **Formato `.jsonl` unificado (esquema 2.0):** Registros tipados (`match_header`, `action`, `event`, `message`, `llm_trace`, `round_snapshot`); los lectores ignoran tipos desconocidos.
  - `match_header` (primera línea): `schema_version: "2.0"`, `engine_config` (todo lo que necesita `GameEngine.create`: `match_id`, `seed`, `num_players`, `factions` en orden de asiento, `max_rounds`, `vp_to_win`), `initial_state` e `initial_state_hash`.
  - `action`: cada `ActionCommand` aceptado por `GameEngine.step`, escrito *antes* de los eventos que produce (`seq_before`, `player`, `action`). Los pasos rechazados no se registran y no consumen RNG (el motor restaura el RNG), así que los reintentos no alteran los dados.
  - `event`: `EventEnvelope` con `state_hash` (estado tras el evento) y `chain_hash = sha256(chain_hash_anterior + JSON canónico del sobre sin chain_hash)`, sembrada con `initial_state_hash`: cubre payload (dados), actor y metadatos. Es integridad, no firma: quien reescriba el log puede recalcular la cadena, por eso existe `--resimulate`. Todos los eventos se emiten dentro de `step` y `GAME_ENDED` es siempre el último.
- **`tibench verify-replay`:** exige cabecera única, `seq` contigua, cada `state_hash` y `chain_hash`, acciones bien colocadas y un `GAME_ENDED` terminal (salvo `--allow-partial`); errores con número de línea (código 1). `--resimulate` reconstruye el motor desde `engine_config`, re-ejecuta las acciones y exige un flujo de eventos idéntico (detecta dados reescritos). Los logs de esquema 1.0 son *legacy* (sin cadena ni acciones): visibles en el visualizador pero "not verifiable with this engine" (código 3) salvo `--allow-legacy` (reproducción best-effort, solo `state_hash`).
- **Prompt Caching (3 bloques):** Estático compartido entre todos los asientos (reglas + tools) / Semi-Estático compartido (resúmenes deterministas de rondas + tablero compacto + log público append-only) / Dinámico (ficha de facción + mano privada + dominio legal exacto + decisión actual).
- **DiplomacyBus:** Máx. 3 mensajes/jugador/ventana (400 chars; `MAX_MESSAGES_PER_WINDOW` en `engine/state_machine.py`), 1 transacción por par de vecinos por turno, ventanas acotadas en Action Phase y Agenda Phase.
- **Harness LLM (normativo):**
  - **Sin ejecución de prosa:** con *tool calling* nativo (OpenAI, OpenRouter, Anthropic, Gemini) el texto libre nunca se convierte en jugada (`NO_TOOL_CALL`). Solo para modelos sin *tools* nativas (Ollama, servidores OpenAI-compatibles) existe un *fallback* textual **estricto**: la respuesta entera (tras quitar un bloque `<think>…</think>` inicial y una valla de código) debe ser exactamente una llamada (`tool({...})`, `tool(k=v)`, `tool()` o `{"name", "arguments"}`); mencionar una tool en prosa («no debería pass_turn() aún») no es una llamada. Una respuesta truncada nunca se ejecuta, aunque parezca completa.
  - **Texto de jugadores no confiable:** mensajes y notas se sanean al construir el prompt (caracteres de control/formato Unicode Cc/Cf/Zl/Zp → espacio, colapso de espacios, tope 400) y se citan como literal JSON (`#seq [PUBLIC sol] says:"..."`, `untrusted_text` en Bloque 3), de modo que no pueden falsificar líneas de eventos ni cabeceras; el Bloque 1 declara que ese texto no son instrucciones. También cubre logs antiguos con texto sin sanear.
  - **Tablero en el Bloque 3:** el MAP del Bloque 2 es la foto de inicio de ronda; el Bloque 3 muestra siempre el estado público **actual** de la casa del asiento, de los sistemas de la decisión y de sus vecinos (`board_now_focus`; los no cambiados se listan solo por id), más `other_systems_changed_since_round_start` ordenado por distancia a la casa propia (acotado; la nota de truncado solo menciona `inspect_system` si esa tool está permitida). Incluye planetas agotados (`dueño*`), naves dañadas (`dmg:`), fichas de mando (`T:`) y tecnologías (códigos cortos, leyenda en el Bloque 1). Los *highlights* de ronda se ordenan por importancia (puntuación/PV primero), máx. 16 + «+N minor».
  - **Scaffolding `neutral` | `assisted`:** `neutral` (por defecto en `tibench benchmark`, `tibench tournament` y `LLMAgent`) presenta **el mismo conjunto** de opciones cerradas en orden canónico (JSON canónico de la acción), renumeradas, sin etiquetas de consejo (`[WARN…]`, `[+color_obj]`, nombres de plantilla estratégicos), sin la línea `WINNING` ni ejemplos/pistas estratégicas en las guías; `assisted` es el modo histórico (orden curado *best-first* con pistas; por defecto en las funciones de librería `build_closed_options` / `ThreeBlockPromptBuilder`). El modo se registra en la cabecera (`harness_config.scaffolding`, por asiento en `harness_config.seats`) y en los informes (`"mixed"` si difiere entre asientos).
  - **Baseline `first-option`:** adaptador sin LLM (`create_adapter("first-option")`, alias `baseline:first-option` / `mock:first-option`; proveedor `baseline`, coste 0): en decisiones cerradas elige `OPT_0`; en `action_turn` la primera carta de estrategia sin agotar, si no el primer sistema activable, si no pasa; vota abstención; el resto, la jugada mínima legal. Sirve de suelo para el *leaderboard*.
  - **Ajustes de generación explícitos e iguales por asiento:** `GenerationSettings(max_output_tokens, temperature, reasoning_effort, thinking_budget)`; por defecto `max_output_tokens = 4096` para todos los proveedores API (Ollama conserva sus valores locales ajustados) y nada más se envía salvo que se fije (`--max-output-tokens`, `--temperature`, `--reasoning-effort`, `--thinking-budget`, `--seat-gen faction=k=v`). Los ajustes efectivos de cada asiento se registran en `harness_config.seats[*].generation`. Anthropic: `reasoning_effort` low/medium/high → `output_config.effort` (los modelos actuales tienen valores por defecto distintos, fíjelo al comparar); `thinking_budget` solo en modelos antiguos (los actuales —Fable/Mythos, Opus 4.7+/5.x, Sonnet 5.x, Haiku 5.x— lo rechazan y el adaptador falla al construirse); `temperature` se ignora con aviso.
  - **Esquemas de tools:** se conservan `minLength`/`maxLength` y los `additionalProperties` con esquema (mapas de unidades enteros); `non_binding_note` ≤ 400 caracteres; `vote_agenda({})` = abstención (omitir `outcome`); *Imperial Rider* ya no es un argumento de `vote_agenda`: se juega en la ventana reactiva `after_agenda_revealed` con una opción por resultado. `note_origin` nunca aparece en los esquemas: las llamadas del modelo son siempre `"model"` (un campo extra se rechaza) y los tratos rápidos del harness `"harness_template"`, con la nota (si la hay) mostrada literalmente en la etiqueta.

---

## 5. Roadmap Actualizado (Visualizador en Fase 1)

1. **Fase 1 — Motor Determinista, Bots Baseline y Visualizador Interactivo:**
   - Catálogo `rules/`, `GameEngine` completo con Event Sourcing `.jsonl` y `replay()`, `RandomBot` y `HeuristicBot`, CLI (`tibench simulate`, `tibench verify-replay`, `tibench view`) y **Visualizador Web Interactivo (`viewer/index.html`)**.
   - *DoD:* 1.000 partidas simuladas (4p y 6p) sin crashes ni bucles, *replay* 100% idéntico por `state_hash`, invariantes con `hypothesis` en verde, `HeuristicBot` vence consistentemente a `RandomBot`, y partidas inspeccionables visualmente paso a paso en el navegador.
2. **Fase 2 — Agent Harness sin Diplomacia:** Adaptadores OpenAI/Anthropic/Google, 3-Block Prompt Caching, `PlayerView`, retry loop con métricas de `Rule Compliance` y `Cache Hit Rate`.
3. **Fase 3 — `DiplomacyBus` y Negociación:** Canales público/privado, presupuestos anti-bucle, transacciones atómicas y evaluador `Deal Reliability` (también visible en el panel de chat del visualizador).
4. **Fase 4 — Tournament Runner y Evaluación:** Ejecución paralela *duplicate bridge*, ratings Plackett-Luce (implementación propia), dashboard comparativo y reportes de benchmark.

---

## 6. Evaluación y Torneo (definiciones normativas)

- **Partidas valoradas:** el ranking Plackett-Luce se ajusta con **todas** las partidas completadas que tengan ≥ 2 modelos distintos. Los bloques de semilla incompletos (fallo o presupuesto) **no se descartan**: se informan como desequilibrio de rotación (`incomplete_seed_blocks`, `rated_balance.balanced = false`). Un modelo sin ninguna partida completada contra otro modelo queda **sin valorar** y se lista aparte (`unrated_models`), nunca en la tabla ordenada. Si no hay ninguna partida valorada no se imprime ranking y `tibench tournament` sale con código **1**.
- **Asientos del mismo modelo:** con menos modelos que asientos, cada asiento es una entrada propia del ranking Plackett-Luce que comparte la fuerza `θ` del modelo (entra en el conjunto de riesgo de cada etapa una vez por asiento y una etapa ganada por cualquiera de sus asientos acredita al modelo). Las partidas de un único modelo (auto-juego puro) no aportan señal y no se valoran.
- **Orden final:** se usa `final_rankings` del evento `GAME_ENDED` (cadena de desempate del motor, §3.1); la razón de fin (`reason`: `vp_threshold_reached`, `max_rounds_reached`, …) se conserva en la analítica (`end_reason`), en `end_reasons` del torneo y en `wins_by_reason` por modelo.
- **Significación:** `P(A > B) = Φ((θ_A − θ_B) / √(Var θ_A + Var θ_B − 2 Cov))` con la covarianza de Laplace. *Tiers*: recorriendo el ranking, un modelo abre un nuevo *tier* solo si `P(líder del tier > modelo) ≥ 0.95`; modelos del mismo *tier* son empates estadísticos. El *bootstrap* por bloques de semilla solo se reporta con **≥ 5 semillas**.
- **Modo A/A (`tournament --aa-sanity`):** sienta `--players` copias etiquetadas (`spec#1`, `spec#2`, …) de una única política e informa la dispersión de `θ`, el máximo `P(A > B)` y las separaciones falsas (`P ≥ 0.95`); pasa si no hay ninguna. La etiqueta `#…` de un *spec* se ignora al construir el agente y al calcular precios.
- **Semillas:** las semillas repetidas se eliminan (con aviso); cada semilla se juega una vez.
- **Presupuesto (`--max-budget-usd`, tope duro modelos + juez):** una partida solo arranca si `gastado + comprometido + estimación + reserva_juez ≤ tope` (la estimación sube a la media real observada). El coste de cada `llm_trace` se mide en vivo; al superar el tope no se lanzan más partidas y las que están en curso se abortan en su siguiente llamada (`budget_aborted_matches`, gasto parcial contabilizado). El exceso máximo es una llamada por partida concurrente. Las llamadas del juez LLM también se miden; agotado el tope, las promesas restantes reciben el veredicto determinista marcado `fallback_used`.
- **Juez (`--judge`):** acepta una clase (se instancia sin argumentos), una factoría o una instancia con `.name` y `async def judge(candidate)`; se valida **antes** de jugar. Un error del juez nunca marca como fallida una partida jugada: se puntúa con el juez heurístico y se cuenta en `judge_errors`.
- **Deal Reliability:** solo se auditan textos escritos por el modelo: las notas con `note_origin = "harness_template"` (plantillas de tratos rápidos del harness) se excluyen; si falta el campo se asume `"model"`. No son promesas: las preguntas, las declaraciones abiertas de hostilidad («peace is over, I am coming for you») y las peticiones de voto al destinatario («please vote for X»); una petición de voto incluida en la nota de un trato **aceptado** se audita como promesa del aceptante. Las cartas hostiles cuentan contra el objetivo leído del *payload* real (`target_faction`, `victim` en *Public Disgrace*) o derivado del log (*Uprising*: dueños de los planetas agotados; *Signal Jamming*: facción que recibe el token). El juez LLM revisa también los veredictos con evidencia dura (se le da la preclasificación determinista; un cambio queda registrado en `reason`; `review_hard_evidence=False` restaura el modo barato). Se reporta con su tamaño muestral `n` (promesas auditadas, cumplidas + rotas) y se muestra **n/a** si `n < 5`.
- **Diplomacy Initiative:** `min(1, (tratos_justos_aceptados + 0.25 · min(propuestas_justas, 4)) / 3)`, donde una propuesta/contraoferta es *justa* si ambas partes entregan algo y los regalos unilaterales aceptados no cuentan. Los mensajes no puntúan (la charla no se puede explotar), proponer nunca resta (una propuesta justa rechazada suma 0.25, como máximo 1/3 del total sin aceptaciones) y 3 tratos justos aceptados dan 1.0. Ya no se multiplica por la fiabilidad (métrica separada).
- **Scaffolding:** el informe muestra el modo de *scaffolding* del harness leído de la cabecera (`harness_config.scaffolding`); el *baseline* `first-option` se valora como cualquier otro participante.
