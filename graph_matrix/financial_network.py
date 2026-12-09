"""
Interactive Financial Network Simulator with a Graph Neural Network (GNN).

Banks are NODES, interbank loans are EDGES (i -> j means "bank i lent money to bank j").
Each bank has variable NODE FEATURES (capital, liquidity, size, interbank exposure).

Two engines run side by side:
  1. A rule-based default CASCADE  (the "ground truth" contagion simulation)
  2. A 2-layer GCN (graph convolutional network, written in pure NumPy) that learns to
     PREDICT which banks will fail from node features + network structure.

Only needs: streamlit, numpy, pandas, networkx, plotly
"""
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

FEATURES = ["capital_ratio", "liquidity_ratio", "assets", "interbank_share"]
FEATURE_HELP = {
    "capital_ratio": "Equity / assets. Higher = bigger loss-absorbing buffer.",
    "liquidity_ratio": "Liquid assets / assets. Counts as a partial buffer.",
    "assets": "Total assets (bank size, in $ millions).",
    "interbank_share": "Share of assets lent to other banks (network exposure).",
}
PINK_SCALE = [[0.0, "#FDE8EF"], [0.35, "#F7B6CB"], [0.7, "#E0507D"], [1.0, "#7A1F3D"]]
LIQUIDITY_WEIGHT = 0.3  # how much of liquid assets counts toward the loss buffer


def _stretch(fn, *args, **kwargs):
    """Full-width widgets that work on both older and newer Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


# ======================================================================
# 1. Network generation
# ======================================================================
def generate_network(n, topology, density, seed, cap_mean, liq_mean, ib_mean, size_spread):
    """Return (features DataFrame, adjacency A, random weights R, layout positions)."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n), dtype=int)

    if topology == "Random":
        G = nx.gnp_random_graph(n, density, seed=seed, directed=True)
        for u, v in G.edges():
            A[u, v] = 1
    elif topology == "Scale-free (hubs)":
        m = max(1, int(round(density * n / 2)))
        G = nx.barabasi_albert_graph(n, min(m, n - 1), seed=seed)
        for u, v in G.edges():
            r = rng.random()
            if r < 0.4:
                A[u, v] = 1
            elif r < 0.8:
                A[v, u] = 1
            else:
                A[u, v] = A[v, u] = 1
    else:  # Core-periphery
        k = max(3, n // 5)
        for i in range(k):
            for j in range(k):
                if i != j:
                    A[i, j] = 1
        for p in range(k, n):
            for c in rng.choice(k, size=min(k, rng.integers(1, 3)), replace=False):
                A[p, c] = 1
                A[c, p] = 1 if rng.random() < 0.7 else 0
        extra = rng.random((n, n)) < density / 4
        A = np.maximum(A, extra.astype(int))
    np.fill_diagonal(A, 0)

    assets = np.exp(rng.normal(np.log(100), size_spread, n))
    df = pd.DataFrame(
        {
            "capital_ratio": np.clip(rng.normal(cap_mean, 0.02, n), 0.02, 0.30),
            "liquidity_ratio": np.clip(rng.normal(liq_mean, 0.04, n), 0.02, 0.40),
            "assets": assets,
            "interbank_share": np.clip(rng.normal(ib_mean, 0.06, n), 0.02, 0.60),
        },
        index=[f"Bank {i + 1}" for i in range(n)],
    ).round(3)

    R = rng.uniform(0.5, 1.5, (n, n))  # random loan-size weights per edge
    und = nx.from_numpy_array(np.maximum(A, A.T))
    pos = nx.spring_layout(und, seed=seed)
    pos = np.array([pos[i] for i in range(n)])
    return df, A, R, pos


def exposure_matrix(A, R, assets, ib_share):
    """E[i, j] = $ that bank i lent to bank j. Each row sums to ib_share_i * assets_i."""
    M = A * R
    rows = M.sum(axis=1, keepdims=True)
    return M / np.where(rows == 0, 1, rows) * (ib_share * assets)[:, None]


# ======================================================================
# 2. Ground truth: default cascade
# ======================================================================
def loss_buffer(df):
    return (df["capital_ratio"] + LIQUIDITY_WEIGHT * df["liquidity_ratio"]).to_numpy() * df["assets"].to_numpy()


def run_cascade(E, buffer, shock_loss, lgd):
    """
    A bank defaults when total losses >= its buffer.
    Losses = outside shock + lgd * (money it lent to banks that already defaulted).
    Repeats until no new bank fails.
    Returns (defaulted bool array, final loss array, number of rounds).
    """
    n = len(buffer)
    defaulted = np.zeros(n, dtype=bool)
    rounds = 0
    while True:
        loss = shock_loss + lgd * (E @ defaulted.astype(float))
        newly = (~defaulted) & (loss >= buffer)
        if not newly.any():
            return defaulted, loss, rounds
        defaulted |= newly
        rounds += 1


# ======================================================================
# 3. GNN (2-layer GCN in pure NumPy)
# ======================================================================
def normalized_adjacency(E):
    """A_hat = D^-1/2 (S + I) D^-1/2  with S = symmetrised exposure weights."""
    n = len(E)
    S = E / E.max() if E.max() > 0 else E.copy()
    S = S + S.T + np.eye(n)
    d = S.sum(axis=1)
    return S / np.sqrt(np.outer(d, d))


def node_feature_matrix(df):
    f = np.column_stack(
        [df["capital_ratio"], df["liquidity_ratio"], np.log(df["assets"]), df["interbank_share"]]
    )
    return (f - f.mean(0)) / (f.std(0) + 1e-9)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def init_params(f, h, rng):
    return {
        "W1": rng.normal(0, np.sqrt(2 / f), (f, h)),
        "b1": np.zeros(h),
        "W2": rng.normal(0, np.sqrt(1 / h), (h, 1)),
        "b2": np.zeros(1),
    }


def gcn_forward(P, A_hat, X):
    """X: (scenarios, nodes, features).  Layer: H' = relu(A_hat X W1),  out = sigmoid(A_hat H' W2)."""
    AX = np.matmul(A_hat, X)
    Z1 = AX @ P["W1"] + P["b1"]
    H = np.maximum(Z1, 0)
    AH = np.matmul(A_hat, H)
    p = sigmoid((AH @ P["W2"] + P["b2"])[..., 0])
    return p, (AX, Z1, AH)


def build_scenarios(df, E, lgd, n_scen, mag_range, rng):
    """Random shock scenarios -> (X, y, shock_mask) for supervised training."""
    n = len(df)
    Z = node_feature_matrix(df)
    buffer = loss_buffer(df)
    assets = df["assets"].to_numpy()
    X = np.zeros((n_scen, n, Z.shape[1] + 1))
    y = np.zeros((n_scen, n))
    mask = np.zeros((n_scen, n), dtype=bool)
    for s in range(n_scen):
        hit = rng.choice(n, size=rng.integers(1, 4), replace=False)
        frac = np.zeros(n)
        frac[hit] = rng.uniform(*mag_range, len(hit))
        defaulted, _, _ = run_cascade(E, buffer, frac * assets, lgd)
        X[s, :, :-1] = Z
        X[s, :, -1] = frac / 0.1
        y[s] = defaulted
        mask[s, hit] = True
    return X, y, mask


def metrics(p, y, shock_mask):
    """Accuracy overall, plus precision/recall/F1 on INDIRECT (contagion) defaults only."""
    pred = p > 0.5
    ind = ~shock_mask
    tp = (pred & (y == 1) & ind).sum()
    fp = (pred & (y == 0) & ind).sum()
    fn = (~pred & (y == 1) & ind).sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": float((pred == (y == 1)).mean()), "precision": float(prec), "recall": float(rec), "f1": float(f1)}


def train_gcn(A_hat, X, y, mask, hidden=16, epochs=300, lr=0.03, seed=0):
    rng = np.random.default_rng(seed)
    S = len(X)
    cut = int(0.8 * S)
    Xtr, ytr, Xte, yte, mte = X[:cut], y[:cut], X[cut:], y[cut:], mask[cut:]
    rate = ytr.mean()
    pos_w = float(np.clip((1 - rate) / rate, 1, 8)) if rate > 0 else 1.0

    P = init_params(X.shape[-1], hidden, rng)
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v = {k: np.zeros_like(x) for k, x in P.items()}
    hist = []

    def bce(p, yy):
        w = np.where(yy == 1, pos_w, 1.0)
        return float(-(w * (yy * np.log(p + 1e-9) + (1 - yy) * np.log(1 - p + 1e-9))).mean())

    for t in range(1, epochs + 1):
        p, (AX, Z1, AH) = gcn_forward(P, A_hat, Xtr)
        w = np.where(ytr == 1, pos_w, 1.0)
        dlog = w * (p - ytr) / ytr.size
        g = {
            "W2": np.einsum("snh,sn->h", AH, dlog)[:, None],
            "b2": np.array([dlog.sum()]),
        }
        dH = np.matmul(A_hat.T, dlog[..., None] * P["W2"][:, 0])
        dZ = dH * (Z1 > 0)
        g["W1"] = np.einsum("snf,snh->fh", AX, dZ)
        g["b1"] = dZ.sum(axis=(0, 1))
        for k in P:  # Adam update
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            P[k] -= lr * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
        if t % 5 == 0 or t == 1:
            pte, _ = gcn_forward(P, A_hat, Xte)
            hist.append({"epoch": t, "train loss": bce(p, ytr), "test loss": bce(pte, yte)})

    pte, _ = gcn_forward(P, A_hat, Xte)
    return P, pd.DataFrame(hist).set_index("epoch"), metrics(pte, yte, mte)


# ======================================================================
# 4. Plotting
# ======================================================================
def network_figure(A, pos, values, assets, defaulted, shocked, hover, title):
    edge_x, edge_y = [], []
    for i, j in zip(*np.nonzero(A)):
        edge_x += [pos[i, 0], pos[j, 0], None]
        edge_y += [pos[i, 1], pos[j, 1], None]
    edges = go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="none",
                       line=dict(width=0.8, color="rgba(201,98,127,0.35)"))
    size = 14 + 34 * np.sqrt(assets / assets.max())
    nodes = go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers+text",
        text=[str(i + 1) for i in range(len(A))], textfont=dict(size=10, color="#3B0A1E"),
        hovertext=hover, hoverinfo="text",
        marker=dict(
            size=size, color=values, colorscale=PINK_SCALE, cmin=0, cmax=1,
            line=dict(width=[4 if d else (3 if s else 1) for d, s in zip(defaulted, shocked)],
                      color=["#3B0A1E" if d else ("#E58BAA" if s else "#FFFFFF") for d, s in zip(defaulted, shocked)]),
            symbol=["star" if s else "circle" for s in shocked],
            colorbar=dict(title="risk", thickness=12, len=0.7),
        ),
    )
    fig = go.Figure([edges, nodes])
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#5A2E3E")),
        showlegend=False, height=560, margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.6)",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


# ======================================================================
# 5. Streamlit page
# ======================================================================
def render_financial_network():
    st.markdown(
        '<h1 class="page-title">Financial Network Simulator</h1><div class="page-rule"></div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Banks are **nodes**, interbank loans are **edges**, and every bank has its own **node features**. "
        "Hit a bank with a shock, watch the failure cascade, and compare it with what a "
        "**Graph Neural Network (GCN)** predicts from the features and the network structure."
    )

    ss = st.session_state

    # ---------------- 1. Network settings ----------------
    with st.expander("1 · Network settings", expanded="fn_net" not in ss):
        c1, c2, c3 = st.columns(3)
        n = c1.slider("Number of banks", 8, 60, 25, key="fn_n")
        topology = c1.selectbox("Topology", ["Random", "Scale-free (hubs)", "Core-periphery"], key="fn_topo")
        density = c2.slider("Connection density", 0.05, 0.40, 0.12, 0.01, key="fn_dens")
        seed = c2.number_input("Random seed", 0, 9999, 7, key="fn_seed")
        size_spread = c2.slider("Size inequality", 0.2, 1.2, 0.6, 0.05, key="fn_spread")
        cap_mean = c3.slider("Avg capital ratio", 0.03, 0.20, 0.06, 0.005, key="fn_cap")
        liq_mean = c3.slider("Avg liquidity ratio", 0.03, 0.30, 0.10, 0.01, key="fn_liq")
        ib_mean = c3.slider("Avg interbank share", 0.05, 0.50, 0.25, 0.01, key="fn_ib")
        if st.button("Generate network", type="primary") or "fn_net" not in ss:
            df, A, R, pos = generate_network(n, topology, density, int(seed), cap_mean, liq_mean, ib_mean, size_spread)
            ss.fn_net = {"A": A, "R": R, "pos": pos}
            ss.fn_df = df
            ss.fn_gen = ss.get("fn_gen", 0) + 1
            ss.pop("fn_model", None)

    A, R, pos = ss.fn_net["A"], ss.fn_net["R"], ss.fn_net["pos"]
    n = len(A)

    # ---------------- 2. Node features (editable) ----------------
    st.subheader("2 · Node features")
    st.caption("Double-click any cell to change a bank's features. Everything below updates with your edits.")
    df = _stretch(
        st.data_editor, ss.fn_df, key=f"fn_editor_{ss.fn_gen}",
        column_config={
            "capital_ratio": st.column_config.NumberColumn("Capital ratio", min_value=0.01, max_value=0.5, step=0.005, format="%.3f", help=FEATURE_HELP["capital_ratio"]),
            "liquidity_ratio": st.column_config.NumberColumn("Liquidity ratio", min_value=0.0, max_value=0.6, step=0.01, format="%.3f", help=FEATURE_HELP["liquidity_ratio"]),
            "assets": st.column_config.NumberColumn("Assets ($M)", min_value=10.0, max_value=5000.0, step=10.0, format="%.1f", help=FEATURE_HELP["assets"]),
            "interbank_share": st.column_config.NumberColumn("Interbank share", min_value=0.0, max_value=0.9, step=0.01, format="%.3f", help=FEATURE_HELP["interbank_share"]),
        },
    )
    df = df.astype(float)
    assets = df["assets"].to_numpy()
    E = exposure_matrix(A, R, assets, df["interbank_share"].to_numpy())
    buffer = loss_buffer(df)
    A_hat = normalized_adjacency(E)
    feat_sig = hash(tuple(np.round(df.to_numpy().ravel(), 4)))

    # ---------------- 3. Shock settings ----------------
    st.subheader("3 · Shock scenario")
    s1, s2, s3 = st.columns(3)
    names = list(df.index)
    shocked_names = s1.multiselect("Banks hit by the shock", names, default=[names[int(np.argmax(E.sum(0)))]], key="fn_hit")
    mag = s2.slider("Shock size (% of the bank's assets)", 1, 40, 15, key="fn_mag") / 100
    lgd = s3.slider("Loss given default", 0.1, 1.0, 0.6, 0.05, key="fn_lgd",
                    help="Fraction of a loan that is lost when the borrower defaults.")

    shock_frac = np.zeros(n)
    for nm in shocked_names:
        shock_frac[names.index(nm)] = mag
    defaulted, loss, rounds = run_cascade(E, buffer, shock_frac * assets, lgd)
    stress = np.clip(loss / buffer, 0, 1)

    # ---------------- 4. Train the GNN ----------------
    st.subheader("4 · Train the GNN")
    t1, t2, t3 = st.columns(3)
    n_scen = t1.slider("Training scenarios", 100, 1000, 400, 50, key="fn_scen")
    epochs = t2.slider("Epochs", 50, 600, 300, 50, key="fn_epochs")
    hidden = t3.slider("Hidden units", 4, 64, 16, 4, key="fn_hidden")
    if st.button("Train GNN"):
        with st.spinner("Simulating shocks and training..."):
            rng = np.random.default_rng(int(ss.get("fn_seed", 0)))
            X, y, mask = build_scenarios(df, E, lgd, n_scen, (0.03, 0.30), rng)
            P, hist, m_gnn = train_gcn(A_hat, X, y, mask, hidden, epochs)
            P0, _, m_base = train_gcn(np.eye(n), X, y, mask, hidden, epochs)  # same model, NO graph
            ss.fn_model = {"P": P, "hist": hist, "gnn": m_gnn, "base": m_base, "lgd": lgd, "sig": feat_sig,
                           "pos_rate": float(y[mask == False].mean())}

    model = ss.get("fn_model")
    if model:
        if model["sig"] != feat_sig or model["lgd"] != lgd:
            st.warning("Features or loss-given-default changed since training. Retrain for accurate predictions.")
        g, b = model["gnn"], model["base"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("GNN F1 (contagion defaults)", f"{g['f1']:.2f}", f"{g['f1'] - b['f1']:+.2f} vs no-graph")
        k2.metric("GNN recall", f"{g['recall']:.2f}")
        k3.metric("GNN precision", f"{g['precision']:.2f}")
        k4.metric("No-graph baseline F1", f"{b['f1']:.2f}")
        st.caption(
            "Scored on held-out scenarios, only on banks that were NOT directly shocked (pure contagion). "
            "The baseline is the same network with the graph connections removed, so any gain comes from message passing."
        )
        st.line_chart(model["hist"], height=200, color=["#E58BAA", "#7A1F3D"])

    # ---------------- 5. Results ----------------
    st.subheader("5 · Results")
    prob = None
    if model:
        Xs = np.zeros((1, n, 5))
        Xs[0, :, :-1] = node_feature_matrix(df)
        Xs[0, :, -1] = shock_frac / 0.1
        prob = gcn_forward(model["P"], A_hat, Xs)[0][0]

    options = ["Simulated cascade (ground truth)"] + (["GNN predicted default probability"] if model else [])
    view = st.radio("Colour nodes by", options, horizontal=True)
    show_gnn = view.startswith("GNN")
    values = prob if show_gnn else stress

    shocked_mask = shock_frac > 0
    hover = [
        f"<b>{names[i]}</b><br>Assets: ${assets[i]:,.0f}M<br>Capital: {df.iloc[i, 0]:.3f} · Liquidity: {df.iloc[i, 1]:.3f}"
        f"<br>Interbank: {df.iloc[i, 3]:.3f}<br>Stress: {stress[i]:.0%}"
        + (f"<br>GNN default prob: {prob[i]:.0%}" if prob is not None else "")
        + f"<br>Status: {'DEFAULTED' if defaulted[i] else 'survives'}"
        for i in range(n)
    ]
    cols = st.columns([3, 1])
    with cols[0]:
        title = "GNN predicted default probability" if show_gnn else "Stress = losses / buffer"
        _stretch(st.plotly_chart, network_figure(A, pos, values, assets, defaulted, shocked_mask, hover, title))
        st.caption("★ shocked bank · dark outline = defaulted · node size = assets · arrows omitted, hover for details.")
    with cols[1]:
        direct = int((defaulted & shocked_mask).sum())
        st.metric("Total defaults", int(defaulted.sum()))
        st.metric("Contagion defaults", int(defaulted.sum()) - direct, help="Banks that failed only because of their neighbours.")
        st.metric("Cascade rounds", rounds)
        st.metric("Assets lost to defaults", f"{assets[defaulted].sum() / assets.sum():.0%}")
        if prob is not None:
            pred = prob > 0.5
            st.metric("GNN agrees with cascade", f"{(pred == defaulted).mean():.0%}")

    table = pd.DataFrame({"Shocked": shocked_mask, "Stress": stress.round(3), "Defaulted (cascade)": defaulted})
    if prob is not None:
        table["GNN default prob"] = prob.round(3)
    table.index = names
    with st.expander("Per-bank results"):
        _stretch(st.dataframe, table)

    # ---------------- 6. Discrete-math link ----------------
    with st.expander("Adjacency matrix & number of paths (A^k)"):
        st.write("Row *i*, column *j* = 1 means bank *i* lent to bank *j*. Raising A to the power *k* counts "
                 "the walks of length *k*, which are the chains along which a failure can travel.")
        k = st.slider("Power k", 1, 5, 2, key="fn_k")
        Ak = np.linalg.matrix_power(A, k)
        _stretch(st.dataframe, pd.DataFrame(Ak, index=names, columns=[str(i + 1) for i in range(n)]))