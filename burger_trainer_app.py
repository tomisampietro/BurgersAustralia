import json
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Set, Optional

import pandas as pd
import streamlit as st


# =========================
# Datos
# =========================

# --- BURGERS ---
BURGERS: Dict[str, List[str]] = {
    "Chicken Burger": [
        "brioche bun",
        "grilled chicken",
        "cheese",
        "tomato",
        "lettuce",
        "mayonnaise",
    ],
    "Kids Slider": [
        "brioche bun",
        "beef slider",
        "cheese",
        "ketchup",
    ],
    "Cheeseburger": [
        "beef",
        "cheese",
        "pickles",
        "ketchup",
        "mustard",
        "brioche bun",
    ],
    "BBQ Bacon Cheeseburger": [
        "beef",
        "bacon",
        "grilled onion",
        "cheese",
        "smokey BBQ sauce",
        "mayonnaise",
        "brioche bun",
    ],
    "Chipotle Beef Burger": [
        "beef",
        "cheese",
        "onion",
        "jalapenos",
        "chipotle mayonnaise",
        "hot sauce",
        "ketchup",
        "brioche bun",
    ],
    "Threepenny Burger": [
        "beef",
        "cheese",
        "lettuce",
        "tomato",
        "pickles",
        "ketchup",
        "special sauce",
        "brioche bun",
    ]
}

# --- FRIES ---
FRIES: Dict[str, List[str]] = {
    "Vegan Loaded Fries": [
        "bowl",
        "fries",
        "chilli beans",
        "vegan sour cream",
        "avocado",
        "corn",
        "onion",
    ],
    "Chipotle Loaded Fries": [
        "bowl",
        "fries",
        "mozzarella",
        "slow cooked beef",
        "smokey BBQ sauce",
        "chipotle mayonnaise",
        "sriracha",
    ],
    "Cheese & Gravy Fries": [
        "bowl",
        "fries",
        "mozzarella",
        "gravy",
    ],
}


DATASETS: Dict[str, Dict[str, List[str]]] = {
    "Burgers": BURGERS,
    "Fries": FRIES,
}

# =========================
# Modo difícil por dataset
# =========================
DIFFICULT_BY_DATASET: Dict[str, List[str]] = {
    "Burgers": [
        "BBQ Bacon Cheeseburger",
        "Chipotle Beef Burger",
        "Threepenny Burger",
    ],
    "Fries": [],
}


# =========================
# Helpers
# =========================
def all_ingredients(items: Dict[str, List[str]]) -> List[str]:
    s: Set[str] = set()
    for ing_list in items.values():
        s.update(ing_list)
    return sorted(s)


# =========================
# Progreso / Stats
# =========================
@dataclass
class ItemStats:
    seen: int = 0
    correct: int = 0
    wrong: int = 0
    last_seen_ts: float = 0.0


def default_stats_for(items: Dict[str, List[str]]) -> Dict[str, ItemStats]:
    return {name: ItemStats() for name in items.keys()}


def serialize_stats_store(stats_store: Dict[str, Dict[str, ItemStats]]) -> str:
    payload = {
        dataset: {k: asdict(v) for k, v in stats.items()}
        for dataset, stats in stats_store.items()
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def deserialize_stats_store(text: str) -> Dict[str, Dict[str, ItemStats]]:
    raw = json.loads(text)
    out: Dict[str, Dict[str, ItemStats]] = {}
    for dataset_name, items in DATASETS.items():
        out[dataset_name] = {}
        ds_raw = raw.get(dataset_name, {})
        for name in items.keys():
            if name in ds_raw:
                out[dataset_name][name] = ItemStats(**ds_raw[name])
            else:
                out[dataset_name][name] = ItemStats()
    return out


def pick_next_item(
    items: Dict[str, List[str]],
    stats: Dict[str, ItemStats],
    only_wrong: bool = False,
    candidates: Optional[List[str]] = None,
) -> str:
    now = time.time()
    pool = candidates[:] if candidates else list(items.keys())

    if only_wrong:
        pool_wrong = [p for p in pool if stats[p].wrong > 0]
        pool = pool_wrong or pool

    if not pool:
        pool = list(items.keys())

    weights: List[float] = []
    for p in pool:
        stp = stats[p]
        recency_boost = min(3.0, (now - (stp.last_seen_ts or 0.0)) / 120.0)
        wrong_boost = 1.0 + (stp.wrong * 2.5)
        mastery_penalty = max(0.25, 1.0 - (stp.correct / max(1, stp.seen)))
        w = (wrong_boost * mastery_penalty) + recency_boost
        weights.append(max(0.1, w))

    return random.choices(pool, weights=weights, k=1)[0]


def build_spaced_reinforcement_sequence(target: str, pool: List[str], repeats: int = 5) -> List[str]:
    others = [p for p in pool if p != target]
    seq: List[str] = []
    for i in range(repeats):
        seq.append(target)
        gap = i
        for _ in range(gap):
            if not others:
                break
            seq.append(random.choice(others))
    return seq


# =========================
# UI
# =========================
st.set_page_config(page_title="Burger Trainer", page_icon="🍔", layout="wide")
st.title("🍔 Burger Trainer (comanda → ingredientes)")

# -------- Session State init --------
if "dataset" not in st.session_state:
    st.session_state.dataset = "Burgers"

if "stats_store" not in st.session_state:
    st.session_state.stats_store = {
        name: default_stats_for(items) for name, items in DATASETS.items()
    }

if "score" not in st.session_state:
    st.session_state.score = 0
if "streak" not in st.session_state:
    st.session_state.streak = 0
if "total" not in st.session_state:
    st.session_state.total = 0

if "practice_mode" not in st.session_state:
    st.session_state.practice_mode = "Todas"
if "selected_items_by_dataset" not in st.session_state:
    st.session_state.selected_items_by_dataset = {name: [] for name in DATASETS.keys()}

# Compatibilidad si venís de una versión anterior
if "selected_items" in st.session_state:
    st.session_state.selected_items_by_dataset[st.session_state.dataset] = st.session_state.selected_items
    del st.session_state["selected_items"]

if "review_queue" not in st.session_state:
    st.session_state.review_queue = []


def get_active_items() -> Dict[str, List[str]]:
    return DATASETS[st.session_state.dataset]


def get_active_stats() -> Dict[str, ItemStats]:
    return st.session_state.stats_store[st.session_state.dataset]


def current_candidates(items: Dict[str, List[str]]) -> Optional[List[str]]:
    if st.session_state.practice_mode == "Selección manual":
        selected = st.session_state.selected_items_by_dataset.get(st.session_state.dataset, [])
        return selected or list(items.keys())
    if st.session_state.practice_mode == "Difícil":
        difficult = DIFFICULT_BY_DATASET.get(st.session_state.dataset, [])
        difficult = [p for p in difficult if p in items]
        return difficult or list(items.keys())
    return None


def current_only_wrong() -> bool:
    return st.session_state.practice_mode == "Reforzar falladas"


def pick_next_with_queue(items: Dict[str, List[str]], stats: Dict[str, ItemStats]) -> str:
    if st.session_state.practice_mode == "Difícil" and st.session_state.review_queue:
        pool = current_candidates(items) or list(items.keys())
        while st.session_state.review_queue:
            nxt = st.session_state.review_queue.pop(0)
            if nxt in pool:
                return nxt
    return pick_next_item(items, stats, only_wrong=current_only_wrong(), candidates=current_candidates(items))


ACTIVE_ITEMS = get_active_items()
ACTIVE_STATS = get_active_stats()
INGREDIENTS_MASTER = all_ingredients(ACTIVE_ITEMS)

if "current" not in st.session_state:
    st.session_state.current = pick_next_with_queue(ACTIVE_ITEMS, ACTIVE_STATS)

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# -------- Sidebar config --------
with st.sidebar:
    st.header("⚙️ Configuración")

    st.session_state.dataset = st.selectbox(
        "Qué practicar",
        options=list(DATASETS.keys()),
        index=list(DATASETS.keys()).index(st.session_state.dataset),
    )

    ACTIVE_ITEMS = get_active_items()
    ACTIVE_STATS = get_active_stats()
    INGREDIENTS_MASTER = all_ingredients(ACTIVE_ITEMS)

    st.divider()

    st.session_state.practice_mode = st.radio(
        "Modo",
        ["Todas", "Reforzar falladas", "Selección manual", "Difícil"],
        index=["Todas", "Reforzar falladas", "Selección manual", "Difícil"].index(st.session_state.practice_mode),
    )

    if st.session_state.practice_mode == "Selección manual":
        st.subheader("🎯 Selector de comandas")
        options = list(ACTIVE_ITEMS.keys())
        current_selection = st.session_state.selected_items_by_dataset.get(st.session_state.dataset, [])

        selected_now = st.multiselect(
            "Elegí qué querés practicar",
            options=options,
            default=[x for x in current_selection if x in options],
            placeholder="Si no elegís nada, salen todas",
            key=f"selector_{st.session_state.dataset}",
        )

        st.session_state.selected_items_by_dataset[st.session_state.dataset] = selected_now

        col_all, col_clear = st.columns(2)
        with col_all:
            if st.button("✅ Seleccionar todas", use_container_width=True, key=f"all_{st.session_state.dataset}"):
                st.session_state.selected_items_by_dataset[st.session_state.dataset] = options
                st.rerun()
        with col_clear:
            if st.button("🧹 Vaciar", use_container_width=True, key=f"clear_{st.session_state.dataset}"):
                st.session_state.selected_items_by_dataset[st.session_state.dataset] = []
                st.rerun()

        if selected_now:
            st.success(f"Practicando {len(selected_now)} de {len(options)} comandas.")
        else:
            st.info("Sin selección → se practican todas.")

    if st.session_state.practice_mode == "Difícil":
        difficult = DIFFICULT_BY_DATASET.get(st.session_state.dataset, [])
        difficult = [p for p in difficult if p in ACTIVE_ITEMS]
        st.subheader("🔥 Modo difícil")
        st.caption("Solo salen estos ítems:")
        st.write(", ".join(difficult) if difficult else "⚠️ No hay lista difícil para este dataset.")
        st.divider()
        st.write("**Cola de refuerzo (próximas):**")
        if not st.session_state.review_queue:
            st.info("Vacía (se llena cuando te equivocás).")
        else:
            st.write(" → ".join(st.session_state.review_queue[:12]) + (" ..." if len(st.session_state.review_queue) > 12 else ""))
        if st.button("🧹 Limpiar cola", use_container_width=True):
            st.session_state.review_queue = []
            st.rerun()

    st.divider()
    st.caption("Tip: Difícil repite lo fallado 5 veces con espaciado.")


# Si current quedó fuera del pool, re-elegir
pool_now = current_candidates(ACTIVE_ITEMS) or list(ACTIVE_ITEMS.keys())
if st.session_state.current not in pool_now:
    st.session_state.current = pick_next_with_queue(ACTIVE_ITEMS, ACTIVE_STATS)

# Ingredientes visibles: si estás en selección manual/difícil, mostramos los ingredientes del set activo
training_items = {name: ACTIVE_ITEMS[name] for name in pool_now if name in ACTIVE_ITEMS}
INGREDIENTS_MASTER = all_ingredients(training_items or ACTIVE_ITEMS)


tab_quiz, tab_repaso, tab_progreso = st.tabs(["🎯 Juego", "📚 Repaso", "💾 Progreso"])


with tab_quiz:
    colA, colB, colC, colD = st.columns(4)
    with colA:
        st.metric("Puntaje", st.session_state.score)
    with colB:
        st.metric("Racha", st.session_state.streak)
    with colC:
        acc = (st.session_state.score / st.session_state.total * 100) if st.session_state.total else 0.0
        st.metric("Precisión (%)", f"{acc:.1f}")
    with colD:
        st.caption(f"Dataset: **{st.session_state.dataset}** · Modo: **{st.session_state.practice_mode}** · Set: **{len(pool_now)} ítems**")

    st.divider()

    item_name = st.session_state.current
    correct_set = set(ACTIVE_ITEMS[item_name])

    st.subheader(f"Comanda: **{item_name}**")
    st.caption("Elegí los ingredientes correctos. En varios casos el orden/top/bottom está incluido en el ingrediente.")

    picked = st.multiselect(
        "Ingredientes / armado",
        options=INGREDIENTS_MASTER,
        default=[],
        key=f"pick_{st.session_state.dataset}_{item_name}_{st.session_state.total}"
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        submit = st.button("✅ Corregir", use_container_width=True)
    with col2:
        next_btn = st.button("➡️ Siguiente (sin corregir)", use_container_width=True)

    if next_btn:
        st.session_state.current = pick_next_with_queue(ACTIVE_ITEMS, ACTIVE_STATS)
        st.session_state.last_result = None
        st.rerun()

    if submit:
        chosen_set = set(picked)
        st.session_state.total += 1

        stp = ACTIVE_STATS[item_name]
        stp.seen += 1
        stp.last_seen_ts = time.time()

        missing = sorted(list(correct_set - chosen_set))
        extra = sorted(list(chosen_set - correct_set))

        if not missing and not extra:
            stp.correct += 1
            st.session_state.score += 1
            st.session_state.streak += 1
            st.session_state.last_result = (True, "¡Perfecto! ✅")
        else:
            stp.wrong += 1
            st.session_state.streak = 0
            msg_parts = ["Te faltó / te sobró algo ❌"]
            if missing:
                msg_parts.append(f"**Faltó:** {', '.join(missing)}")
            if extra:
                msg_parts.append(f"**Sobraba:** {', '.join(extra)}")
            msg_parts.append(f"**Correcto era:** {', '.join(sorted(list(correct_set)))}")
            st.session_state.last_result = (False, "\n\n".join(msg_parts))

            if st.session_state.practice_mode == "Difícil":
                pool = current_candidates(ACTIVE_ITEMS) or list(ACTIVE_ITEMS.keys())
                st.session_state.review_queue = [x for x in st.session_state.review_queue if x != item_name]
                seq = build_spaced_reinforcement_sequence(target=item_name, pool=pool, repeats=5)
                st.session_state.review_queue = (seq + st.session_state.review_queue)[:60]

        st.session_state.current = pick_next_with_queue(ACTIVE_ITEMS, ACTIVE_STATS)
        st.rerun()

    if st.session_state.last_result is not None:
        ok, msg = st.session_state.last_result
        (st.success if ok else st.error)(msg)

    st.divider()

    wrong_rows = []
    for name, s in ACTIVE_STATS.items():
        if s.wrong > 0:
            wrong_rows.append((name, s.wrong, s.seen, s.correct))
    wrong_rows.sort(key=lambda x: (-x[1], -x[2]))

    st.subheader("❌ Ítems donde te equivocaste")
    if not wrong_rows:
        st.info("Todavía no hay errores registrados.")
    else:
        df_wrong = pd.DataFrame(wrong_rows, columns=["Comanda", "Errores", "Vistas", "Aciertos"])
        st.dataframe(df_wrong, use_container_width=True, hide_index=True)


with tab_repaso:
    st.subheader("📚 Tabla completa (comanda → ingredientes / armado)")
    rows = [{"Comanda": name, "Ingredientes / armado": ", ".join(ings)} for name, ings in ACTIVE_ITEMS.items()]
    df = pd.DataFrame(rows).sort_values("Comanda")
    st.dataframe(df, use_container_width=True, hide_index=True)


with tab_progreso:
    st.subheader("💾 Exportar / Importar progreso")

    colx, coly = st.columns(2)

    with colx:
        st.write("**Exportar** (JSON):")
        st.download_button(
            "⬇️ Descargar progreso",
            data=serialize_stats_store(st.session_state.stats_store),
            file_name="progreso_burgers.json",
            mime="application/json",
            use_container_width=True
        )

    with coly:
        st.write("**Importar** (subí tu progreso_burgers.json):")
        up = st.file_uploader("Subí tu progreso_burgers.json", type=["json"])
        if up is not None:
            try:
                text = up.read().decode("utf-8")
                st.session_state.stats_store = deserialize_stats_store(text)
                st.success("Progreso importado ✅")
            except Exception as e:
                st.error(f"No pude importar ese archivo: {e}")

    st.divider()

    if st.button("🧹 Resetear progreso", use_container_width=True):
        st.session_state.stats_store = {name: default_stats_for(items) for name, items in DATASETS.items()}
        st.session_state.score = 0
        st.session_state.streak = 0
        st.session_state.total = 0
        st.session_state.review_queue = []
        ACTIVE_ITEMS = get_active_items()
        ACTIVE_STATS = get_active_stats()
        st.session_state.current = pick_next_with_queue(ACTIVE_ITEMS, ACTIVE_STATS)
        st.session_state.last_result = None
        st.success("Listo: progreso reseteado.")
