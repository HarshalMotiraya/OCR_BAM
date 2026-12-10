import streamlit as st
import numpy as np
import pandas as pd
from dataset import ALPHABET_5X3, TARGETS_2, TARGETS_4
from bam_core import train_bam, recall_bam, hamming_distance

st.set_page_config(
    page_title="5x3 BAM OCR & Noise-Recovery Simulator",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Interactive 5×3 BAM OCR & Noise-Recovery Simulator")
st.caption(
    "Bidirectional Associative Memory (Kosko, 1988) — Train on 5×3 bipolar character grids, "
    "inject pixel noise, and trace forward/backward resonance."
)

# ---------------------------------------------------------
# 1. Sidebar: Network Configuration & Training Pairs
# ---------------------------------------------------------
st.sidebar.header("1. Network Training Setup")

mode = st.sidebar.radio(
    "Storage Mode",
    options=["2 Letters (2-bit orthogonal targets)", "4 Letters (4-bit Walsh targets)"],
    index=0,
)

all_letters = list(ALPHABET_5X3.keys())

if mode.startswith("2 Letters"):
    preset = st.sidebar.selectbox(
        "Quick Presets (from Notes & Exam)",
        options=["Custom Selection", "Exam Q.3: P vs R", "Notebook: A vs C", "Notebook Pg 4: X vs O"],
        index=1,
    )
    if preset == "Exam Q.3: P vs R":
        default_letters = ["P", "R"]
    elif preset == "Notebook: A vs C":
        default_letters = ["A", "C"]
    elif preset == "Notebook Pg 4: X vs O":
        default_letters = ["X", "O"]
    else:
        default_letters = ["P", "R"]

    col_s1, col_s2 = st.sidebar.columns(2)
    l1 = col_s1.selectbox("Letter 1 (Y₁ = [-1, 1])", all_letters, index=all_letters.index(default_letters[0]))
    l2 = col_s2.selectbox("Letter 2 (Y₂ = [1, 1])", all_letters, index=all_letters.index(default_letters[1]))
    selected_letters = [l1, l2]
    target_vectors = TARGETS_2
else:
    selected_letters = st.sidebar.multiselect(
        "Select up to 4 Letters (Walsh/Hadamard Codes)",
        options=all_letters,
        default=["C", "I", "L", "X"],
        max_selections=4,
    )
    if len(selected_letters) < 2:
        st.sidebar.warning("Select at least 2 letters to train the BAM network.")
        st.stop()
    target_vectors = TARGETS_4[: len(selected_letters)]

hold_zero = st.sidebar.checkbox(
    "Hold previous state when net_input == 0",
    value=False,
    help="When unchecked, net_input == 0 outputs 0 (exposing ambiguity as in Exam Q.3.5).",
)

# Train BAM network
X_train = [ALPHABET_5X3[ch] for ch in selected_letters]
W = train_bam(X_train, target_vectors)

# Display trained associations & pairwise Hamming distances
st.sidebar.markdown("---")
st.sidebar.subheader("Trained Associations")
for ch, y_vec in zip(selected_letters, target_vectors):
    st.sidebar.code(f"'{ch}'  <-->  Y = {y_vec.tolist()}")

if len(selected_letters) == 2:
    dh = hamming_distance(X_train[0], X_train[1])
    st.sidebar.metric("Pairwise Hamming Distance (d_H)", f"{dh} / 15 bits")
    err_tol = max(0, (dh - 1) // 2)
    st.sidebar.caption(f"Guaranteed single-class error radius: ~{err_tol} bit(s)")

# ---------------------------------------------------------
# 2. Session State for Interactive 5x3 Input Grid
# ---------------------------------------------------------
if "grid_vec" not in st.session_state:
    st.session_state.grid_vec = ALPHABET_5X3[selected_letters[0]].copy()
if "last_loaded_letter" not in st.session_state:
    st.session_state.last_loaded_letter = selected_letters[0]

# ---------------------------------------------------------
# 3. Main Workspace: Left (Noisy Input) | Right (Recall)
# ---------------------------------------------------------
left_col, mid_col, right_col = st.columns([1.15, 0.9, 1.35])

with left_col:
    st.subheader("2. Interactive 5×3 Input Grid")

    # Template loader & noise controls
    load_choice = st.selectbox("Load Clean Letter Template", options=all_letters, index=all_letters.index(selected_letters[0]))
    btn_c1, btn_c2, btn_c3 = st.columns(3)
    if btn_c1.button("Load Template", use_container_width=True):
        st.session_state.grid_vec = ALPHABET_5X3[load_choice].copy()
        st.session_state.last_loaded_letter = load_choice
    if btn_c2.button("Clear (-1)", use_container_width=True):
        st.session_state.grid_vec = -np.ones(15, dtype=int)
    if btn_c3.button("Invert All", use_container_width=True):
        st.session_state.grid_vec = -st.session_state.grid_vec

    # Random bit-flip noise injector
    noise_col1, noise_col2 = st.columns([2, 1])
    k_bits = noise_col1.slider("Random Noise (Flip k pixels)", min_value=1, max_value=8, value=1)
    if noise_col2.button("Inject Noise", use_container_width=True):
        flip_indices = np.random.choice(15, size=k_bits, replace=False)
        st.session_state.grid_vec[flip_indices] *= -1

    st.markdown("**Click any pixel below to toggle (+1 / -1):**")

    # Render clickable 5x3 grid
    for r in range(5):
        cols = st.columns(3)
        for c in range(3):
            idx = r * 3 + c
            val = st.session_state.grid_vec[idx]
            label = f"⬛ +1 ({idx+1})" if val == 1 else f"⬜ -1 ({idx+1})"
            if cols[c].button(label, key=f"px_{idx}", use_container_width=True):
                st.session_state.grid_vec[idx] *= -1
                st.rerun()

    st.caption(f"Flattened Input X (1×15): `{st.session_state.grid_vec.tolist()}`")

# Run Bidirectional Recall
x_input = st.session_state.grid_vec
x_reconstructed, y_recalled, history = recall_bam(x_input, W, max_iters=10, hold_zero=hold_zero)

# Match recalled Y against trained target vectors
matched_letter = "Ambiguous / Unknown"
for ch, y_vec in zip(selected_letters, target_vectors):
    if np.array_equal(y_recalled, y_vec):
        matched_letter = ch
        break

with mid_col:
    st.subheader("3. BAM Prediction")
    if matched_letter != "Ambiguous / Unknown":
        st.success(f"### Detected: **{matched_letter}**")
    else:
        st.warning("### Detected: **Ambiguous**")

    st.metric("Recalled Target Code (Y)", str(y_recalled.tolist()))
    st.metric("Final Lyapunov Energy (E)", f"{history[-1]['energy']}")
    st.metric("Iterations to Converge", f"{len(history)}")

    # Show difference vs clean reference if loaded
    clean_ref = ALPHABET_5X3[load_choice]
    corrupted_bits = hamming_distance(x_input, clean_ref)
    st.caption(f"Difference from clean '{load_choice}': **{corrupted_bits}** pixel(s)")

with right_col:
    st.subheader("4. Reconstructed 5×3 Output")
    st.markdown("Result after backward resonance ($Y \\cdot W^T$):")

    # Render non-interactive reconstructed 5x3 visual grid
    rec_grid = x_reconstructed.reshape(5, 3)
    for r in range(5):
        r_cols = st.columns(3)
        for c in range(3):
            idx = r * 3 + c
            val = rec_grid[r, c]
            bg = "#1f77b4" if val == 1 else "#f0f2f6"
            fg = "white" if val == 1 else "#31333F"
            r_cols[c].markdown(
                f"<div style='background:{bg}; color:{fg}; text-align:center; "
                f"padding:10px; border-radius:6px; font-weight:bold; margin-bottom:6px;'>"
                f"{'+1' if val == 1 else '-1'}</div>",
                unsafe_allow_html=True,
            )

    st.caption(f"Reconstructed X (1×15): `{x_reconstructed.tolist()}`")

# ---------------------------------------------------------
# 5. Bottom Tabs: Iteration Trace, Weight Matrix & Heatmap
# ---------------------------------------------------------
st.markdown("---")
tab1, tab2, tab3 = st.tabs([
    "🔄 Bidirectional Step-by-Step Trace",
    "🧮 Weight Matrix (W) & Transpose (Wᵀ)",
    "🔥 Distinguishing-Pixel Heatmap",
])

with tab1:
    st.markdown("Step-by-step forward ($X \\to Y$) and backward ($Y \\to X$) pass history:")
    trace_rows = []
    for item in history:
        trace_rows.append({
            "Step": item["step"],
            "Forward Net Input (y_in = X·W)": str(item["y_in"]),
            "Activated Y": str(item["y"]),
            "Backward Net Input (x_in = Y·Wᵀ)": str(item["x_in"]),
            "Reconstructed X": str(item["x"]),
            "Lyapunov Energy (E)": item["energy"],
        })
    st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)

with tab2:
    w_col1, w_col2 = st.columns(2)
    with w_col1:
        st.markdown(f"**Hebbian Weight Matrix $W$ ({W.shape[0]}×{W.shape[1]})**")
        w_df = pd.DataFrame(
            W,
            index=[f"Pixel {i+1}" for i in range(15)],
            columns=[f"Col {j+1} (y_{j+1})" for j in range(W.shape[1])],
        )
        st.dataframe(w_df, use_container_width=True)

    with w_col2:
        st.markdown(f"**Transpose Matrix $W^T$ ({W.shape[1]}×{W.shape[0]})**")
        wt_df = pd.DataFrame(
            W.T,
            index=[f"y_{j+1}" for j in range(W.shape[1])],
            columns=[f"x_{i+1}" for i in range(15)],
        )
        st.dataframe(wt_df, use_container_width=True)

with tab3:
    st.markdown(
        "**Column 1 of $W$ reshaped into a 5×3 grid** — Non-zero entries highlight the exact "
        "distinguishing pixels that separate the trained characters (zero entries are shared/cancelled pixels)."
    )
    col1_grid = W[:, 0].reshape(5, 3)
    hm_cols = st.columns([1, 1.5])
    with hm_cols[0]:
        for r in range(5):
            g_cols = st.columns(3)
            for c in range(3):
                val = int(col1_grid[r, c])
                if val > 0:
                    bg, fg = "#2ca02c", "white"
                elif val < 0:
                    bg, fg = "#d62728", "white"
                else:
                    bg, fg = "#e6e9ef", "#555555"
                g_cols[c].markdown(
                    f"<div style='background:{bg}; color:{fg}; text-align:center; "
                    f"padding:14px; border-radius:6px; font-weight:bold; margin-bottom:6px;'>"
                    f"{val:+d}</div>",
                    unsafe_allow_html=True,
                )
    with hm_cols[1]:
        st.info(
            "**How to read this heatmap:**\n"
            "- **Green (+)** / **Red (-):** Pixels where the trained characters differ. "
            "Flipping these specific pixels directly affects classification!\n"
            "- **Gray (0):** Shared pixels that cancel out in Column 1 (as noted in your notebook: "
            "*'special because it gives ability to detect the letter'*)."
        )