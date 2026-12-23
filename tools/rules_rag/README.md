# Buscador de reglas oficiales de TI4

Busca por palabras clave (BM25, Python puro, sin dependencias) en las reglas de Twilight Imperium 4: base, Prophecy of Kings, Codex I–IV y Thunder's Edge.

**Es solo una herramienta de desarrollo**, para contrastar el motor con las reglas oficiales. Los modelos que juegan no la ven: el benchmark usa TI4-Lite, y su `lookup_rule` consulta solo las reglas Lite (`src/tibench/rules/rulebook.py`).

```bash
tools/rules_rag/ti4 "space cannon wormhole"            # los 8 mejores resultados, con cita
tools/rules_rag/ti4 "Sabotage" --src cards --full      # filtra por fuente, texto completo
tools/rules_rag/ti4 --grep "PLANETARY SHIELD"          # todas las coincidencias
tools/rules_rag/ti4 --id 128                           # un fragmento concreto
```

En Windows: `python -I tools/rules_rag/search.py "..."`.

Los textos están en inglés, así que conviene buscar en inglés. Fuentes para `--src`: `lrr`, `faq`, `cards`, `codex`, `te` (Thunder's Edge), `pdf-lrr`, `pdf-rulebook`, `pdf-ltp`.

El índice (`chunks.jsonl`, ignorado por git) se genera en la primera búsqueda. Si cambias algo en `sources/`, regenéralo con `python3 -I tools/rules_rag/build_index.py`.

## Al tocar reglas del motor

1. Busca la regla y la carta concreta. Precedencia: carta (la versión Codex más reciente) > LRR > Learn to Play. El FAQ comunitario no es oficial.
2. Si TI4-Lite se aparta a propósito de la regla oficial, anótalo en `docs/SPEC.md` §3.

Origen y derechos de los textos: [SOURCES.md](SOURCES.md).
