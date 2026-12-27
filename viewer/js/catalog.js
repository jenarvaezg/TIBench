// Complete TI4-Lite v1 rulebook catalog for live-tabletop visualization.

export const DEFAULT_FACTION_COLORS = {
  sol: "#3b82f6",
  hacan: "#f59e0b",
  barony: "#ef4444",
  jol_nar: "#a855f7",
  sardakk: "#f97316",
  xxcha: "#10b981",
};

export const FACTION_ABBR = {
  sol: "SO",
  hacan: "HA",
  barony: "BA",
  jol_nar: "JN",
  sardakk: "SA",
  xxcha: "XX",
};

export const FACTIONS = {
  sol: {
    name: "The Federation of Sol",
    short: "Sol",
    color: "#3b82f6",
    commodities: 4,
    flagship: "Genesis",
    flagshipStats: "Cost 8 • Combat 5(×2) • Move 1 • Cap 12 • Sustain",
    abilities: [
      "Orbital Drop: Acción de componente, gasta 1 Strategy Token para desplegar 2 Infantry en un planeta que controles.",
      "Versatile: Ganas +1 Command Token adicional en Status Phase (+3 en total).",
    ],
  },
  hacan: {
    name: "The Emirates of Hacan",
    short: "Hacan",
    color: "#f59e0b",
    commodities: 6,
    flagship: "Wrath of Kenara",
    flagshipStats: "Cost 8 • Combat 7(×2) • Move 1 • Cap 3 • Sustain (+1 tirada por 1 TG)",
    abilities: [
      "Masters of Trade: No gastas Strategy Token para la secundaria de Trade.",
      "Guild Ships: Puedes negociar transacciones con jugadores no vecinos.",
      "Arbiters: Puedes intercambiar Cartas de Acción en transacciones.",
    ],
  },
  barony: {
    name: "The Barony of Letnev",
    short: "Barony",
    color: "#ef4444",
    commodities: 2,
    flagship: "Arc Secundus",
    flagshipStats: "Cost 8 • Combat 5(×2) • Move 1 • Cap 3 • Bombardment 5(×3) • Sustain",
    abilities: [
      "Munitions Reserves: Al inicio de ronda espacial, gasta 2 TG para repetir dados fallados.",
      "Armada: Límite de flota en cada sistema igual a Fleet Pool + 2.",
    ],
  },
  jol_nar: {
    name: "The Universities of Jol-Nar",
    short: "Jol-Nar",
    color: "#a855f7",
    commodities: 4,
    flagship: "J.N.S. Hylarim",
    flagshipStats: "Cost 8 • Combat 6(×2) • Move 1 • Cap 3 • Sustain (9-10 = +2 hits)",
    abilities: [
      "Fragile: Aplica -1 a todas tus tiradas de combate.",
      "Brilliant: Al hacer la secundaria de Technology, puedes resolver la primaria.",
      "Analytical: Ignora 1 prerrequisito al investigar tecnologías no-upgrade.",
    ],
  },
  sardakk: {
    name: "Sardakk N'orr",
    short: "Sardakk",
    color: "#f97316",
    commodities: 3,
    flagship: "C'Morran N'orr",
    flagshipStats: "Cost 8 • Combat 6(×2) • Move 1 • Cap 3 • Sustain (+1 a otras naves en sistema)",
    abilities: [
      "Unrelenting: Aplica +1 a todas tus tiradas de combate.",
    ],
  },
  xxcha: {
    name: "The Xxcha Kingdom",
    short: "Xxcha",
    color: "#10b981",
    commodities: 4,
    flagship: "Loncara Ssodu",
    flagshipStats: "Cost 8 • Combat 7(×2) • Move 1 • Cap 3 • Space Cannon 5(×3, rango 1) • Sustain",
    abilities: [
      "Peace Accords: Tras Diplomacy primaria/secundaria, toma 1 planeta neutral adyacente.",
      "Quash: Al revelarse una Agenda, gasta 1 Strategy Token para descartarla y revelar otra.",
    ],
  },
};

export const STRATEGY_CARDS = {
  leadership: {
    id: "leadership",
    name: "Leadership",
    initiative: 1,
    color: "#ef4444",
    primary: "Gana 3 Command Tokens; puedes gastar 3 Influencia por cada token extra.",
    secondary: "Gasta 3 Influencia por cada Command Token (sin gastar Strategy Token).",
  },
  diplomacy: {
    id: "diplomacy",
    name: "Diplomacy",
    initiative: 2,
    color: "#f97316",
    primary: "Elige un sistema (no Mecatol) que controles (rivales colocan ficha ahí); prepara hasta 2 planetas.",
    secondary: "Gasta 1 Strategy Token para preparar hasta 2 planetas agotados.",
  },
  politics: {
    id: "politics",
    name: "Politics",
    initiative: 3,
    color: "#eab308",
    primary: "Elige nuevo Speaker, roba 2 Action Cards, mira las 2 agendas superiores.",
    secondary: "Gasta 1 Strategy Token para robar 2 Action Cards.",
  },
  construction: {
    id: "construction",
    name: "Construction",
    initiative: 4,
    color: "#22c55e",
    primary: "Coloca 1 PDS o 1 Space Dock en un planeta controlado, más 1 PDS adicional.",
    secondary: "Gasta 1 Strategy Token (colocado en el sistema) para construir 1 PDS o 1 Space Dock.",
  },
  trade: {
    id: "trade",
    name: "Trade",
    initiative: 5,
    color: "#06b6d4",
    primary: "Gana 3 Trade Goods, rellena Commodities y elige jugadores con secundaria gratis.",
    secondary: "Gasta 1 Strategy Token (o gratis si elegido / Hacan) para rellenar Commodities.",
  },
  warfare: {
    id: "warfare",
    name: "Warfare",
    initiative: 6,
    color: "#3b82f6",
    primary: "Retira 1 de tus Command Tokens del tablero y redistribuye tus Command Tokens.",
    secondary: "Gasta 1 Strategy Token para producir en tu Home System sin activarlo.",
  },
  technology: {
    id: "technology",
    name: "Technology",
    initiative: 7,
    color: "#6366f1",
    primary: "Investiga 1 tecnología gratis; puedes gastar 6 Recursos para investigar una segunda.",
    secondary: "Gasta 1 Strategy Token y 4 Recursos para investigar 1 tecnología.",
  },
  imperial: {
    id: "imperial",
    name: "Imperial",
    initiative: 8,
    color: "#a855f7",
    primary: "Puntúa 1 Objetivo Público ya; +1 PV si controlas Mecatol Rex, si no roba 1 Objetivo Secreto.",
    secondary: "Gasta 1 Strategy Token para robar 1 Objetivo Secreto.",
  },
};

export const STRATEGY_CARD_ORDER = [
  "leadership",
  "diplomacy",
  "politics",
  "construction",
  "trade",
  "warfare",
  "technology",
  "imperial",
];

export const TECHNOLOGIES = {
  antimass_deflectors: { name: "Antimass Deflectors", color: "blue", prereqs: {}, desc: "Atraviesa/entra en campos de asteroides; -1 a Space Cannon enemigos." },
  gravity_drive: { name: "Gravity Drive", color: "blue", prereqs: { blue: 1 }, desc: "+1 Movimiento a 1 nave por acción táctica." },
  plasma_scoring: { name: "Plasma Scoring", color: "red", prereqs: {}, desc: "+1 dado adicional en Bombardment y Space Cannon." },
  duranium_armor: { name: "Duranium Armor", color: "red", prereqs: { red: 1 }, desc: "Tras cada ronda de combate, repara 1 unidad dañada que no usó Sustain esta ronda." },
  sarween_tools: { name: "Sarween Tools", color: "yellow", prereqs: {}, desc: "Reduce en 1 el coste total de recursos al producir unidades." },
  graviton_laser_system: { name: "Graviton Laser System", color: "yellow", prereqs: { yellow: 1 }, desc: "Tus impactos de Space Cannon deben asignarse a naves no-Fighter si es posible." },
  neural_motivator: { name: "Neural Motivator", color: "green", prereqs: {}, desc: "Roba 2 Action Cards en Status Phase en lugar de 1." },
  hyper_metabolism: { name: "Hyper Metabolism", color: "green", prereqs: { green: 1 }, desc: "Gana 3 Command Tokens en Status Phase en lugar de 2." },
  carrier_ii: { name: "Carrier II", color: "unit_upgrade", prereqs: { blue: 2 }, desc: "Mejora Carriers a Move 2, Capacity 6." },
  dreadnought_ii: { name: "Dreadnought II", color: "unit_upgrade", prereqs: { blue: 2, yellow: 1 }, desc: "Mejora Dreadnoughts a Move 2 e inmunidad a Direct Hit." },
  cruiser_ii: { name: "Cruiser II", color: "unit_upgrade", prereqs: { green: 1, yellow: 1, red: 1 }, desc: "Mejora Cruisers a Combat 6, Move 3, Capacity 1." },
  pds_ii: { name: "PDS II", color: "unit_upgrade", prereqs: { yellow: 1, red: 1 }, desc: "Mejora PDS a Space Cannon 5 y dispara a sistemas adyacentes." },
};

export const TECH_COLOR_HEX = {
  blue: "#38bdf8",
  red: "#f87171",
  yellow: "#facc15",
  green: "#4ade80",
  unit_upgrade: "#e2e8f0",
};

export const ACTION_CARDS = {
  sabotage: { name: "Sabotage", timing: "Reactiva", desc: "Cancela una Carta de Acción recién jugada." },
  direct_hit: { name: "Direct Hit", timing: "Sustain", desc: "Destruye una nave que acaba de usar Sustain Damage (salvo Dreadnought II)." },
  morale_boost: { name: "Morale Boost", timing: "Combate", desc: "+1 a todas tus tiradas de combate durante esta ronda." },
  shields_holding: { name: "Shields Holding", timing: "Combate", desc: "Cancela hasta 2 impactos en combate espacial." },
  skilled_retreat: { name: "Skilled Retreat", timing: "Combate", desc: "Mueve tus naves a un sistema adyacente sin enemigos y coloca ficha de mando." },
  flank_speed: { name: "Flank Speed", timing: "Activación", desc: "+1 de movimiento a todas tus naves en esta acción táctica." },
  unexpected_action: { name: "Unexpected Action", timing: "Componente", desc: "Retira 1 ficha de mando tuya del tablero y devuélvela a refuerzos." },
  imperial_rider: { name: "Imperial Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, +1 PV." },
  leadership_rider: { name: "Leadership Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, ganas 3 Command Tokens." },
  diplomacy_rider: { name: "Diplomacy Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, los demás colocan una ficha en un sistema que controles." },
  politics_rider: { name: "Politics Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, robas 3 Cartas de Acción y eres Speaker." },
  construction_rider: { name: "Construction Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, colocas 1 Space Dock gratis." },
  trade_rider: { name: "Trade Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, ganas 5 Trade Goods." },
  warfare_rider: { name: "Warfare Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, colocas 1 Dreadnought en un sistema con tus naves." },
  technology_rider: { name: "Technology Rider", timing: "Agenda", desc: "Predice resultado de agenda (no votas); si aciertas, investigas 1 tecnología." },
  mining_initiative: { name: "Mining Initiative", timing: "Componente", desc: "Gana TG igual al mayor valor de recursos entre tus planetas." },
  focused_research: { name: "Focused Research", timing: "Componente", desc: "Gasta 4 TG para investigar 1 tecnología." },
  rise_of_a_messiah: { name: "Rise of a Messiah", timing: "Componente", desc: "Coloca 1 Infantry en cada planeta que controles." },
  uprising: { name: "Uprising", timing: "Componente", desc: "Agota todos los planetas rivales en un sistema no-Home y gana TG por sus recursos." },
  signal_jamming: { name: "Signal Jamming", timing: "Componente", desc: "Coloca 1 ficha de mando rival en un sistema no-Home." },
  cripple_defenses: { name: "Cripple Defenses", timing: "Invasión", desc: "Destruye todos los PDS en 1 planeta del sistema activo." },
  parley: { name: "Parley", timing: "Invasión", desc: "Devuelve las fuerzas terrestres invasoras al espacio." },
  public_disgrace: { name: "Public Disgrace", timing: "Estrategia", desc: "Obliga a un jugador a elegir otra Carta de Estrategia." },
  veto: { name: "Veto", timing: "Agenda", desc: "Descarta la agenda revelada y revela una nueva." },
  bribery: { name: "Bribery", timing: "Agenda", desc: "Gasta TG para sumar esa cantidad de votos extra a tu opción." },
  economic_initiative: { name: "Economic Initiative", timing: "Componente", desc: "Prepara todos los planetas culturales que controles." },
  industrial_initiative: { name: "Industrial Initiative", timing: "Componente", desc: "Gana 1 Trade Good por cada planeta industrial que controles." },
  lucky_shot: { name: "Lucky Shot", timing: "Componente", desc: "Destruye 1 Dreadnought, Cruiser o Destroyer en un sistema donde controles un planeta." },
  repeal_law: { name: "Repeal Law", timing: "Componente", desc: "Descarta 1 Ley en juego." },
  emergency_repairs: { name: "Emergency Repairs", timing: "Combate", desc: "Al inicio de ronda de combate, repara todas tus unidades dañadas en el sistema activo." },
  bunker: { name: "Bunker", timing: "Invasión", desc: "Aplica -4 a las tiradas de Bombardment contra tus planetas en esta invasión." },
  disable: { name: "Disable", timing: "Invasión", desc: "Los PDS rivales pierden Planetary Shield y Space Cannon durante esta invasión." },
  fire_team: { name: "Fire Team", timing: "Invasión", desc: "Repite los dados fallados en la primera ronda de combate terrestre de esta invasión." },
  maneuvering_jets: { name: "Maneuvering Jets", timing: "Space Cannon", desc: "Cancela 1 impacto producido por Space Cannon rival." },
  distinguished_councilor: { name: "Distinguished Councilor", timing: "Agenda", desc: "Añade 5 votos adicionales a la opción por la que votaste." },
};

export const OBJECTIVES = {
  corner_the_market: { name: "Corner the Market", stage: "I", vp: 1, desc: "Controla 4 planetas con el mismo rasgo (Cultural/Industrial/Hazardous)." },
  develop_weaponry: { name: "Develop Weaponry", stage: "I", vp: 1, desc: "Posee 2 tecnologías de mejora de unidad (Unit Upgrade)." },
  diversify_research: { name: "Diversify Research", stage: "I", vp: 1, desc: "Posee 2 tecnologías en cada uno de 2 colores distintos." },
  erect_a_monument: { name: "Erect a Monument", stage: "I", vp: 1, desc: "Gasta 8 recursos." },
  expand_borders: { name: "Expand Borders", stage: "I", vp: 1, desc: "Controla 6 planetas en sistemas que no sean Home." },
  found_research_outposts: { name: "Found Research Outposts", stage: "I", vp: 1, desc: "Controla 3 planetas con especialidad tecnológica." },
  intimidate_council: { name: "Intimidate Council", stage: "I", vp: 1, desc: "Ten 1 o más naves en 2 sistemas adyacentes a Mecatol Rex." },
  lead_from_the_front: { name: "Lead from the Front", stage: "I", vp: 1, desc: "Gasta 3 tokens de Tactic y/o Strategy." },
  negotiate_trade_routes: { name: "Negotiate Trade Routes", stage: "I", vp: 1, desc: "Gasta 5 Trade Goods." },
  sway_the_council: { name: "Sway the Council", stage: "I", vp: 1, desc: "Gasta 8 de influencia." },
  centralize_galactic_trade: { name: "Centralize Galactic Trade", stage: "II", vp: 2, desc: "Gasta 10 Trade Goods." },
  conquer_the_weak: { name: "Conquer the Weak", stage: "II", vp: 2, desc: "Controla 1 planeta en el Home System de otro jugador." },
  form_galactic_brain_trust: { name: "Form Galactic Brain Trust", stage: "II", vp: 2, desc: "Controla 5 planetas con especialidad tecnológica." },
  found_a_golden_age: { name: "Found a Golden Age", stage: "II", vp: 2, desc: "Gasta 16 recursos." },
  galvanize_the_people: { name: "Galvanize the People", stage: "II", vp: 2, desc: "Gasta 6 tokens de Tactic y/o Strategy." },
  manipulate_galactic_law: { name: "Manipulate Galactic Law", stage: "II", vp: 2, desc: "Gasta 16 de influencia." },
  master_the_sciences: { name: "Master the Sciences", stage: "II", vp: 2, desc: "Posee 2 tecnologías en cada uno de los 4 colores." },
  revolutionize_warfare: { name: "Revolutionize Warfare", stage: "II", vp: 2, desc: "Posee 3 tecnologías de mejora de unidad." },
  subdue_the_galaxy: { name: "Subdue the Galaxy", stage: "II", vp: 2, desc: "Controla 11 planetas en sistemas que no sean Home." },
  unify_the_colonies: { name: "Unify the Colonies", stage: "II", vp: 2, desc: "Controla 6 planetas con el mismo rasgo." },
  destroy_their_greatest_ship: { name: "Destroy Their Greatest Ship", stage: "S-Act", vp: 1, desc: "Destruye el Flagship de otro jugador." },
  spark_a_rebellion: { name: "Spark a Rebellion", stage: "S-Act", vp: 1, desc: "Gana un combate contra el jugador líder en PV." },
  make_an_example_of_their_world: { name: "Make an Example of Their World", stage: "S-Act", vp: 1, desc: "Usa Bombardment para eliminar las últimas fuerzas terrestres de un planeta." },
  turn_their_fleets_to_dust: { name: "Turn Their Fleets to Dust", stage: "S-Act", vp: 1, desc: "Usa Space Cannon para destruir las últimas naves rivales de un sistema." },
  unveil_flagship: { name: "Unveil Flagship", stage: "S-Act", vp: 1, desc: "Gana un combate espacial en un sistema con tu Flagship." },
  become_the_gatekeeper: { name: "Become the Gatekeeper", stage: "S-Sta", vp: 1, desc: "Ten naves en un wormhole Alpha y en un wormhole Beta." },
  control_the_region: { name: "Control the Region", stage: "S-Sta", vp: 1, desc: "Ten 1 o más naves en 6 sistemas distintos." },
  occupy_the_seat_of_the_empire: { name: "Occupy the Seat of the Empire", stage: "S-Sta", vp: 1, desc: "Controla Mecatol Rex y ten ≥3 naves en su sistema." },
  learn_the_secrets_of_the_cosmos: { name: "Learn the Secrets of the Cosmos", stage: "S-Sta", vp: 1, desc: "Ten naves en 3 sistemas adyacentes a una anomalía." },
  form_a_spy_network: { name: "Form a Spy Network", stage: "S-Sta", vp: 1, desc: "Ten 5 o más Cartas de Acción en mano." },
  cut_supply_lines: { name: "Cut Supply Lines", stage: "S-Sta", vp: 1, desc: "Ten 1 o más naves en el mismo sistema que un Space Dock de otro jugador." },
  establish_a_perimeter: { name: "Establish a Perimeter", stage: "S-Sta", vp: 1, desc: "Ten 4 unidades PDS en el tablero." },
  forge_an_alliance: { name: "Forge an Alliance", stage: "S-Sta", vp: 1, desc: "Controla 4 planetas culturales." },
  fuel_the_war_machine: { name: "Fuel the War Machine", stage: "S-Sta", vp: 1, desc: "Ten 3 Space Docks en el tablero." },
  gather_a_mighty_fleet: { name: "Gather a Mighty Fleet", stage: "S-Sta", vp: 1, desc: "Ten 5 Dreadnoughts en el tablero." },
  master_the_laws_of_physics: { name: "Master the Laws of Physics", stage: "S-Sta", vp: 1, desc: "Posee 4 tecnologías del mismo color." },
  mine_rare_metals: { name: "Mine Rare Metals", stage: "S-Sta", vp: 1, desc: "Controla 4 planetas peligrosos (Hazardous)." },
  monopolize_production: { name: "Monopolize Production", stage: "S-Sta", vp: 1, desc: "Controla 4 planetas industriales." },
  threaten_enemies: { name: "Threaten Enemies", stage: "S-Sta", vp: 1, desc: "Ten 1 o más naves en un sistema adyacente al Home System de otro jugador." },
};

export const AGENDAS = {
  anti_intellectual_revolution: { name: "Anti-Intellectual Revolution", kind: "LEY", outcome: "FOR/AGAINST", desc: "FOR: Al investigar tech agotas 1 planeta. AGAINST: Quien tenga ≥3 techs pierde 1 TG." },
  fleet_regulations: { name: "Fleet Regulations", kind: "LEY", outcome: "FOR/AGAINST", desc: "FOR: Máximo 4 tokens en Fleet Pool. AGAINST: Todos ganan +1 Fleet Token." },
  holy_planet_of_ixth: { name: "Holy Planet of Ixth", kind: "LEY", outcome: "PLANETA", desc: "El controlador del planeta elegido gana +1 PV (lo pierde si cambia de dueño)." },
  minister_of_commerce: { name: "Minister of Commerce", kind: "LEY", outcome: "JUGADOR", desc: "Cuando el elegido rellena sus Commodities, gana +1 TG por cada vecino." },
  minister_of_peace: { name: "Minister of Peace", kind: "LEY", outcome: "JUGADOR", desc: "El elegido puede descartar esta ley para cancelar una activación rival en su contra." },
  enforced_travel_ban: { name: "Enforced Travel Ban", kind: "LEY", outcome: "FOR/AGAINST", desc: "FOR: Wormholes α y β quedan desactivados. AGAINST: Naves en wormholes ganan 1 TG." },
  shared_research: { name: "Shared Research", kind: "LEY", outcome: "FOR/AGAINST", desc: "FOR: Las naves pueden cruzar Nebulosas. AGAINST: Speaker coloca ficha en su Home." },
  economic_equality: { name: "Economic Equality", kind: "DIRECTIVA", outcome: "FOR/AGAINST", desc: "FOR: Todos ponen sus TG a 5. AGAINST: Todos pierden sus TG (a 0)." },
  incentive_program: { name: "Incentive Program", kind: "DIRECTIVA", outcome: "FOR/AGAINST", desc: "FOR: Revela un Objetivo Etapa I extra. AGAINST: Revela un Objetivo Etapa II extra." },
  mutiny: { name: "Mutiny", kind: "DIRECTIVA", outcome: "FOR/AGAINST", desc: "FOR: Quienes votaron FOR ganan +1 PV. AGAINST: Quienes votaron FOR pierden 1 PV." },
  seed_of_an_empire: { name: "Seed of an Empire", kind: "DIRECTIVA", outcome: "FOR/AGAINST", desc: "FOR: Líderes en PV ganan +1 PV. AGAINST: Últimos en PV ganan +1 PV." },
  subsidized_studies: { name: "Subsidized Studies", kind: "DIRECTIVA", outcome: "FOR/AGAINST", desc: "FOR: Quienes tengan menos techs ganan 1 gratis. AGAINST: Con ≥4 techs ganan 2 TG." },
  arms_reduction: { name: "Arms Reduction", kind: "DIRECTIVA", outcome: "FOR/AGAINST", desc: "FOR: Destruye Dreadnoughts por encima de 2. AGAINST: Todos ganan 1 Cruiser en Home." },
  core_mining: { name: "Core Mining", kind: "DIRECTIVA", outcome: "PLANETA", desc: "Destruye mitad de Infantry en el planeta elegido; su dueño gana 4 TG." },
  colonial_redistribution: { name: "Colonial Redistribution", kind: "DIRECTIVA", outcome: "PLANETA", desc: "Destruye Infantry en el planeta; el jugador con menos PV lo conquista con 1 Infantry." },
};

export const PROMISSORY_NOTES = {
  support_for_the_throne: { name: "Support for the Throne", short: "SfTT", desc: "+1 PV mientras la tengas; se devuelve (-1 PV) si activas un sistema con unidades del emisor." },
  ceasefire: { name: "Ceasefire", short: "Ceasefire", desc: "Cuando el emisor active un sistema con tus unidades, puedes jugarla para impedir que mueva naves." },
  trade_agreement: { name: "Trade Agreement", short: "Trade Agr", desc: "Cuando el emisor rellene Commodities, pasan a ti como Trade Goods y la nota vuelve." },
  political_secret: { name: "Political Secret", short: "Pol Secret", desc: "Al revelar agenda, impide al emisor votar o jugar cartas de acción en ella." },
};

export const UNIT_INFO = {
  flagship: { abbr: "FS", name: "Flagship", cost: 8, limit: 1, combat: "5-7×2", move: 1, cap: 3, sustain: true },
  dreadnought: { abbr: "DN", name: "Dreadnought", cost: 4, limit: 5, combat: "5", move: 1, cap: 1, sustain: true },
  carrier: { abbr: "CA", name: "Carrier", cost: 3, limit: 4, combat: "9", move: 1, cap: 4, sustain: false },
  cruiser: { abbr: "CR", name: "Cruiser", cost: 2, limit: 8, combat: "7", move: 2, cap: 0, sustain: false },
  destroyer: { abbr: "DD", name: "Destroyer", cost: 1, limit: 8, combat: "9", move: 2, cap: 0, sustain: false },
  fighter: { abbr: "FF", name: "Fighter", cost: 0.5, limit: null, combat: "9", move: 0, cap: 0, sustain: false },
  infantry: { abbr: "IN", name: "Infantry", cost: 0.5, limit: null, combat: "8", move: 0, cap: 0, sustain: false },
  pds: { abbr: "PDS", name: "PDS", cost: 0, limit: 6, combat: "SC 6", move: 0, cap: 0, sustain: false },
  space_dock: { abbr: "SD", name: "Space Dock", cost: 0, limit: 3, combat: "—", move: 0, cap: 3, sustain: false },
};

export const UNIT_ABBR = Object.fromEntries(
  Object.entries(UNIT_INFO).map(([k, v]) => [k, v.abbr])
);

export const TRAIT_COLORS = {
  cultural: "#38bdf8",
  industrial: "#4ade80",
  hazardous: "#f87171",
};
