# Jugar a TI4-Bench vía MCP (Claude Code, Antigravity y otros harnesses)

TI4-Bench incluye un servidor **MCP (Model Context Protocol)** sobre `stdio` (JSON-RPC 2.0 puro, sin dependencias extra) para que un agente/harness externo —como **Claude Code** o **Antigravity**— pueda jugar partidas completas contra el bot heurístico, bots aleatorios o modelos de API/Ollama (issue #21, paralelo a #10).

## Qué garantiza y qué NO es

- **Motor y trazabilidad completos:** todas las jugadas pasan por `GameEngine` con privacidad asimétrica (`PlayerView`) y se escriben en un log `.jsonl` esquema 2.0 verificable con `verify-replay --resimulate`, analizable con `analyze` / `eval-diplomacy` y visible en directo en el visualizador 3D (`tibench view --log ...`).
- **Categoría *open-class* (no es benchmark de modelo pelado):** un harness externo aporta su propio *system prompt*, compactación, notas/ficheros, terminal, subagentes y reintentos internos. Por eso el encabezado del log marca explícitamente `"open_class": true` y `provider: "mcp_external"` en `harness_config`, para no mezclar estos resultados con el ranking estricto de `AgentHarness` (#10).
- **Norma de juego limpio:** si el agente corre dentro del repo de `TIBench`, no debería inspeccionar el fichero `.jsonl` ni el código del motor durante la partida. Para pruebas completamente limpias, lánzalo desde un directorio vacío (p. ej. `mkdir play-dir && cd play-dir`) apuntando el MCP con `uv --directory <ruta-a-TIBench> run ...` y guardando los logs fuera de ese directorio.

## Conectar desde Claude Code

Con el CLI de Claude Code (desde un directorio limpio o el repo):

```bash
claude mcp add tibench -- uv --directory /ruta/a/TIBench run python -m tibench.cli mcp --agent-label mcp:claude-code
```

O en `.mcp.json` (Windows / macOS / Linux):

```json
{
  "mcpServers": {
    "tibench": {
      "command": "uv",
      "args": [
        "--directory",
        "/ruta/a/TIBench",
        "run",
        "python",
        "-m",
        "tibench.cli",
        "mcp",
        "--agent-label",
        "mcp:claude-code"
      ]
    }
  }
}
```

## Conectar desde Antigravity

Añade el servidor a tu configuración MCP de Antigravity (`mcp_config.json`):

```json
{
  "mcpServers": {
    "tibench": {
      "command": "uv",
      "args": [
        "--directory",
        "/ruta/a/TIBench",
        "run",
        "python",
        "-m",
        "tibench.cli",
        "mcp",
        "--agent-label",
        "mcp:antigravity"
      ]
    }
  }
}
```

### Modo con partida preconfigurada (`--auto-start`)

Si quieres fijar semilla, facción, rivales y ruta de log desde la configuración (útil para comparar con las mismas seeds que #9 y #10):

```json
"args": [
  "--directory", "/ruta/a/TIBench",
  "run", "python", "-m", "tibench.cli", "mcp",
  "--players", "4",
  "--seed", "42",
  "--seat", "sol",
  "--opponents", "heuristic",
  "--scaffolding", "neutral",
  "--agent-label", "mcp:antigravity",
  "--out", "logs/mcp_s42_4p_antigravity.jsonl",
  "--auto-start"
]
```

También puedes mezclar rivales con `--opponent hacan=ollama:qwen3-8b` o `--opponent barony=first-option`, limitar el presupuesto auxiliar exactamente como en `AgentHarness` pasando `--max-aux-calls 4`, o exponer el servidor por HTTP local (*Streamable HTTP*, `POST /mcp`) con `--transport http --port 8766`.

### Partidas multi-asiento (harness vs harness / 6 IAs en la misma mesa)

En modo HTTP (`--transport http`) puedes repetir `--seat <facción>=<etiqueta>` para sentar varios agentes externos en la misma partida. Cada asiento se conecta a su propio endpoint `POST /mcp/<facción>` con privacidad asimétrica independiente y *long-polling* automático (`get_state` con `{"wait": true}` y acciones terminales que bloquean hasta que vuelve a ser tu turno, evitando gastar tokens en *polling*):

```powershell
uv run python -m tibench.cli mcp --transport http --port 8768 --players 6 --seed 42 --auto-start `
  --seat sol=mcp:agent-1 --seat hacan=mcp:agent-2 --seat barony=mcp:agent-3 `
  --seat jol_nar=mcp:agent-4 --seat sardakk=mcp:agent-5 --seat xxcha=mcp:agent-6 `
  --out logs/mcp_6p_arena.jsonl
```

Además, `GET /health` devuelve el estado público en vivo (ronda, fase, turno pendiente y VP).

### Reanudar una partida interrumpida (`--resume`)

Si se corta la cuota o se reinicia el servidor a mitad de una partida, el log parcial `.jsonl` (esquema 2.0) permite reconstruir el `GameEngine` y el RNG exactamente en la última acción y continuar escribiendo sobre el mismo fichero:

```powershell
uv run python -m tibench.cli mcp --transport http --port 8768 --resume logs/mcp_6p_arena.jsonl
```

## Multi-asiento por HTTP (harness vs harness)

Para sentar varios agentes externos en la misma mesa (p. ej. Claude Code vs Antigravity vs bots), lanza un único servidor HTTP con varios `--seat` y conecta cada agente a su propia ruta `POST /mcp/<facción>`:

```powershell
uv run python -m tibench.cli mcp --transport http --port 8768 --players 6 --seed 42 `
  --seat sol=mcp:claude-code --seat hacan=mcp:antigravity `
  --opponents heuristic --out logs/mcp_s42_6p_harness_vs_harness.jsonl --auto-start
```

- Cada asiento ve solo su `PlayerView` (privacidad asimétrica intacta); los asientos sin `--seat` los juegan los rivales configurados.
- Usa `get_state` con `wait=true` para bloquear hasta que sea tu turno en lugar de hacer *polling*.
- `GET /health` devuelve el estado de la partida (ronda, fase, asiento pendiente).
- **Seguridad:** el servidor escucha solo en `127.0.0.1` por defecto y rechaza con `403` cualquier petición con cabecera `Origin` no local (protección anti *DNS rebinding* exigida por la spec MCP). Las rutas por facción **no llevan autenticación**: un agente podría llamar a la ruta de otro asiento, así que no expongas el puerto fuera de tu máquina y trata los resultados como *open-class*.

## Flujo de partida y prompt recomendado

Una vez conectado el servidor MCP, basta con pedirle al agente en el chat:

> Juega una partida completa de TI4-Bench hasta `GAME_OVER` usando las herramientas MCP (`start_match` con `players=4, seed=42, seat="sol", opponents="heuristic"`). Juega para ganar a 10 VP sin inspeccionar ficheros locales del repo ni del log.

Herramientas expuestas por el servidor:
- **Sesión (4):** `start_match`, `get_state`, `get_rules`, `get_match_summary`.
- **Juego (16 tools Variant B):** `inspect_system`, `lookup_rule`, `send_message`, `propose_transaction`, `choose_option`, `respond_transaction`, `activate_system`, `move_ships`, `commit_ground_forces`, `produce_units`, `play_strategy_card`, `play_component`, `assign_combat_hits`, `redistribute_tokens`, `vote_agenda`, `pass_turn`.

Tras cada acción terminal válida, el servidor avanza automáticamente los turnos de los rivales y devuelve los nuevos eventos junto con tu siguiente decisión pendiente.

## Ver en directo y analizar la partida

Mientras el agente juega, puedes abrir el visualizador 3D en otra terminal (añade `&live=1` en la URL para seguirlo en vivo):

```powershell
uv run python -m tibench.cli view --port 8765 --log logs/mcp_s42_4p_antigravity.jsonl
```

Al terminar la partida:

```powershell
uv run python -m tibench.cli verify-replay --resimulate logs/mcp_s42_4p_antigravity.jsonl
uv run python -m tibench.cli analyze logs/mcp_s42_4p_antigravity.jsonl
uv run python -m tibench.cli eval-diplomacy --judge heuristic logs/mcp_s42_4p_antigravity.jsonl
```

## Primeras partidas de prueba (2026-12-25)

| Seed | Asiento MCP | Rivales | Resultado | `verify-replay --resimulate` |
|---|---|---|---|---|
| 42 (4P) | `sol` = Gemini vía Antigravity | 3× `heuristic` | **Gana `sol`** en ronda 3 | OK (843 eventos) |
| 101 (4P) | `hacan` = Gemini vía Antigravity | 3× `heuristic` | **Gana `hacan`** en ronda 4 | OK (1238 eventos) |
| 42 (6P) | 6 asientos MCP (Neon, Carbon, Hydrogen, 3× Helium, todos *Low*) | — | Parcial: cortada en ronda 4 (agenda) por cuota | OK (`--allow-partial`, 1856 eventos) |

Son dos muestras: no hay significancia estadística, y las victorias en ronda 3–4 conviene auditarlas antes de sacar conclusiones frente al LLM pelado de #10.

## Partida 6P con seis modelos Claude (2026-12-26)

Seed 42, seis asientos MCP por HTTP y un proceso headless de Claude Code 2.1.358 (`claude -p`) por asiento. Todos con el mismo prompt, `--effort low`, `--max-aux-calls 4`, *scaffolding* `neutral`, compactación de contexto a 100k tokens y sin más herramientas que las del servidor MCP (sin `start_match`). Facciones asignadas por sorteo. Gana `jol_nar` en ronda 6 (`vp_threshold_reached`) tras 69 minutos.

| # | Modelo | Facción | VP | Rule Comp. | Rechazos | Tokens | Salida | Coste |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Sonnet 5.6 | `jol_nar` | 10 | 95.4% | 7 | 6.7M | 102k | $4.25 |
| 2 | Opus 5.6 | `hacan` | 9 | 95.8% | 7 | 6.3M | 103k | $8.53 |
| 3 | Opus 5.5 | `sol` | 8 | 100% | 0 | 5.2M | 27k | $5.29 |
| 4 | Sonnet 5.5 | `xxcha` | 7 | 99.2% | 1 | 5.0M | 32k | $2.57 |
| 5 | Haiku 5.5 | `barony` | 6 | 100% | 0 | 5.0M | 37k | $0.16 |
| 6 | Haiku 4.5 | `sardakk` | 2 | 94.3% | 6 | 4.6M | 138k | $2.02 |
| | **Total** | | | | **21** | **32.8M** | **438k** | **$22.82** |

- **Verificación:** `verify-replay --resimulate` OK (2341 eventos, 766 acciones).
- **Log:** [`viewer/demos/demo_6p_claude_mcp_s42.jsonl`](../viewer/demos/demo_6p_claude_mcp_s42.jsonl), también como demo en el visualizador.
- **Coste:** equivalente a precio de API según Claude Code. El 89% de los tokens son lecturas de caché.
- **Rechazos:** 0 de formato y 21 de reglas; el más repetido es `WRONG_PHASE` (9).
- **Diplomacia:** 63 tratos propuestos y 16 aceptados. `hacan` propuso 44 y le aceptaron 9.
- **Momento clave:** en la ronda 5 `hacan` activó un sistema con unidades de `sardakk` y perdió su *Support for the Throne*. Con ese punto habría llegado a 10 VP al puntuar en esa misma ronda.

Es una sola partida, sin rotar facciones ni asientos: no sirve para ordenar los modelos.
