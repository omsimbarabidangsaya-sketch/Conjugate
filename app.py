"""Conjugate Beam Method Solver — Streamlit + Plotly + SymPy.
Units: kN, m, kN·m.  Loads: downward positive.  Point moment M0: clockwise positive.
Sign convention for results: M sagging +, θ counter-clockwise +, Δ upward + (negative = downward).
"""
import numpy as np, pandas as pd, sympy as sp, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Conjugate Beam Solver", page_icon="🏗️", layout="wide")
x, s = sp.symbols("x s")
EI = sp.Symbol("EI", positive=True)
R = lambda v: sp.nsimplify(v, rational=True)
T = lambda e: sp.latex(e).replace("Rc", "R^{*}").replace("Mc", "M^{*}")
TOL = 1e-9
SUP_R = {"Pin": 2, "Roller": 1, "Fixed": 3, "Guided": 2, "Internal Hinge": 0, "Free Overhang": 0}
LP, LU, LT_, LM = "Point Load P", "UDL w", "Triangular/Trapezoidal w1→w2", "Point Moment M0"
MK = {"Pin": "triangle-up", "Roller": "circle", "Fixed": "square", "Guided": "diamond",
      "Internal Hinge": "circle", "Free": "x"}


# ───────────────────────── data helpers / presets ─────────────────────────
def zdf(r): return pd.DataFrame(r, columns=["x_start", "x_end", "k"], dtype=float)
def sdf_(r): return pd.DataFrame(r, columns=["Type", "x"]).astype({"x": float})
def ldf_(r): return pd.DataFrame(r, columns=["Type", "x_start", "x_end", "Value1", "Value2"]).astype(
    {"x_start": float, "x_end": float, "Value1": float, "Value2": float})

PRESETS = {
    "Simply Supported UDL": dict(L=6.0, z=[[0, 6, 1]], s=[["Pin", 0], ["Roller", 6]],
                                 l=[[LU, 0, 6, 10, 0]]),
    "Overhanging + Triangular Load": dict(L=8.0, z=[[0, 8, 1]], s=[["Pin", 0], ["Roller", 5]],
                                          l=[[LT_, 0, 5, 0, 12], [LP, 8, 0, 10, 0]]),
    "Compound Beam (Hinge + Stepped EI)": dict(L=10.0, z=[[0, 5, 2], [5, 10, 1]],
                                               s=[["Fixed", 0], ["Internal Hinge", 5], ["Roller", 10]],
                                               l=[[LU, 0, 5, 8, 0], [LP, 8, 0, 20, 0]]),
    "Indeterminate 3-Support Beam": dict(L=9.0, z=[[0, 9, 1]],
                                         s=[["Pin", 0], ["Roller", 4.5], ["Roller", 9]],
                                         l=[[LU, 0, 9, 10, 0]]),
}
ss = st.session_state


def set_preset(name):
    P = PRESETS[name]
    ss.cfg = dict(L=P["L"], var=len(P["z"]) > 1, z=zdf(P["z"]), s=sdf_(P["s"]), l=ldf_(P["l"]))
    ss.ver = ss.get("ver", 0) + 1


if "cfg" not in ss:
    ss.screen, ss.show_sm = 1, None
    set_preset("Simply Supported UDL")


def go_to(n): ss.screen = n


def parse(c):
    L = float(c["L"])
    sup = []
    for _, r in c["s"].dropna(subset=["Type", "x"]).iterrows():
        t, xs = r["Type"], float(r["x"])
        if not -TOL <= xs <= L + TOL: raise ValueError(f"Support at x = {xs:g} m is outside the span.")
        xs = min(max(xs, 0.0), L)
        if t in ("Fixed", "Guided") and TOL < xs < L - TOL:
            raise ValueError("Fixed and Guided supports are only supported at the beam ends in this app.")
        if t == "Internal Hinge" and not TOL < xs < L - TOL:
            raise ValueError("An internal hinge must lie strictly inside the span.")
        sup.append((t, xs))
    sup.sort(key=lambda q: q[1])
    loads = []
    for _, r in c["l"].dropna(subset=["Type"]).iterrows():
        t = r["Type"]
        a, b, v1, v2 = [0.0 if pd.isna(r[k]) else float(r[k]) for k in ("x_start", "x_end", "Value1", "Value2")]
        if t in (LP, LM):
            if not 0 <= a <= L: raise ValueError(f"Load at x = {a:g} m is outside the span.")
            loads.append(dict(t="P" if t == LP else "M", x=a, v=v1))
        else:
            if not 0 <= a < b <= L: raise ValueError("Distributed loads need 0 ≤ x_start < x_end ≤ L.")
            loads.append(dict(t="U" if t == LU else "T", a=a, b=b, w1=v1, w2=v1 if t == LU else v2))
    zones = [(0.0, L, 1.0)]
    if c["var"]:
        z = c["z"].dropna().sort_values("x_start")
        zones = [(float(a), float(b), float(k)) for a, b, k in z.values]
        ok = zones and abs(zones[0][0]) < 1e-6 and abs(zones[-1][1] - L) < 1e-6 and \
            all(abs(zones[i][1] - zones[i + 1][0]) < 1e-6 for i in range(len(zones) - 1)) and all(k > 0 for *_, k in zones)
        if not ok: raise ValueError("EI zones must be contiguous, cover 0 → L, and have k > 0.")
    pts = {0.0, L} | {xs for _, xs in sup} | {e for a, b, _ in zones for e in (a, b)}
    for l in loads: pts |= {l["x"]} if l["t"] in "PM" else {l["a"], l["b"]}
    return dict(L=L, sup=sup, loads=loads, zones=zones, bp=sorted({round(p, 9) for p in pts}))


zk = lambda sp_, xm: next(k for a, b, k in sp_["zones"] if a - 1e-9 <= xm <= b + 1e-9)


# ───────────────────────── statics + conjugate engine ─────────────────────────
class Unstable(Exception): pass


def sect(F, Mo, D, xm, X):
    """Bending moment at X from everything located left of xm.
    F: (x, upward force) · Mo: (x, CCW moment) · D: (a, b, upward intensity f(s))."""
    e = sp.Integer(0)
    for xi, f in F:
        if xi < xm: e += f * (X - R(xi))
    for xi, m in Mo:
        if xi < xm: e -= m
    for a, b, f in D:
        if a < xm: e += sp.integrate(f * (X - s), (s, R(a), R(b) if xm >= b else X))
    return e


def lin_solve(eqs, unk):
    if not unk or len(unk) != len(eqs): raise Unstable()
    sol = sp.solve(eqs, unk, dict=True)
    if not sol or any(u not in sol[0] or sol[0][u].free_symbols & set(unk) for u in unk): raise Unstable()
    return sol[0]


def fy(F, D): return sum(f for _, f in F) + sum(sp.integrate(f, (s, R(a), R(b))) for a, b, f in D)


def solve_real(P):
    L = P["L"]; F, Mo, unk, H, D = [], [], [], [], []
    for t, xs in P["sup"]:
        n = f"{xs:g}"
        if t in ("Pin", "Roller", "Fixed"): u = sp.Symbol(f"R_{n}"); unk.append(u); F.append((xs, u))
        if t in ("Fixed", "Guided"): u = sp.Symbol(f"M_{n}"); unk.append(u); Mo.append((xs, u))
        if t == "Internal Hinge": H.append(xs)
    for l in P["loads"]:
        if l["t"] == "P": F.append((l["x"], -R(l["v"])))
        elif l["t"] == "M": Mo.append((l["x"], -R(l["v"])))
        else:
            a, b, w1, w2 = R(l["a"]), R(l["b"]), R(l["w1"]), R(l["w2"])
            D.append((l["a"], l["b"], -(w1 + (w2 - w1) * (s - a) / (b - a))))
    eqs = [(r"\sum F_y=0", fy(F, D)), (r"\sum M_{x=L}=0\ (\circlearrowleft +)", sect(F, Mo, D, L + 1, R(L)))]
    eqs += [(rf"M(x={h:g})=0\ \text{{(hinge)}}", sect(F, Mo, D, h - 1e-9, R(h))) for h in H]
    sol = lin_solve([e for _, e in eqs], unk)
    F = [(a, f.subs(sol)) for a, f in F]; Mo = [(a, m.subs(sol)) for a, m in Mo]
    pcs = []
    for a, b in zip(P["bp"][:-1], P["bp"][1:]):
        M = sp.expand(sect(F, Mo, D, (a + b) / 2, x)); k = zk(P, (a + b) / 2)
        pcs.append(dict(a=a, b=b, k=k, M=M, V=sp.diff(M, x), w=M / (R(k) * EI)))
    return dict(unk=unk, sol=sol, eqs=eqs, pieces=pcs)


def solve_conj(P, real):
    L = P["L"]; D = [(p["a"], p["b"], p["w"].subs(x, s)) for p in real["pieces"]]
    F, Mo, unk, H, tab, mk = [], [], [], [], [], []
    for e in (0.0, L):
        ts = [t for t, xs in P["sup"] if abs(xs - e) < TOL and t in ("Pin", "Roller", "Fixed", "Guided")]
        t = ts[0] if ts else None; n = f"{e:g}"
        if t in ("Pin", "Roller"):
            u = sp.Symbol(f"Rc_{n}"); unk.append(u); F.append((e, u)); mk.append((e, "Pin"))
            c, why = "Pin / roller (end)", "Δ = 0 ⇒ M* = 0;  θ ≠ 0 ⇒ V* ≠ 0"
        elif t == "Fixed":
            mk.append((e, "Free")); c, why = "Free end", "θ = 0, Δ = 0 ⇒ V* = 0, M* = 0"
        elif t == "Guided":
            u = sp.Symbol(f"Mc_{n}"); unk.append(u); Mo.append((e, u)); mk.append((e, "Guided"))
            c, why = "Guided (slider) end", "θ = 0 ⇒ V* = 0;  Δ ≠ 0 ⇒ M* ≠ 0"
        else:
            ur, um = sp.Symbol(f"Rc_{n}"), sp.Symbol(f"Mc_{n}"); unk += [ur, um]
            F.append((e, ur)); Mo.append((e, um)); mk.append((e, "Fixed"))
            c, why = "Fixed end", "free end: θ ≠ 0, Δ ≠ 0 ⇒ V* ≠ 0, M* ≠ 0"
        tab.append((t or "Free end", f"{e:g}", c, why))
    for t, xs in P["sup"]:
        if TOL < xs < L - TOL:
            n = f"{xs:g}"
            if t in ("Pin", "Roller"):
                H.append(xs); mk.append((xs, "Internal Hinge"))
                tab.append((t, n, "Internal hinge", "Δ = 0 ⇒ M* = 0;  θ continuous ⇒ V* continuous"))
            elif t == "Internal Hinge":
                u = sp.Symbol(f"Rc_{n}"); unk.append(u); F.append((xs, u)); mk.append((xs, "Roller"))
                tab.append((t, n, "Interior roller", "θ jumps ⇒ V* jumps;  Δ continuous ⇒ M* continuous"))
    eqs = [(r"\sum F_y^{*}=0", fy(F, D)), (r"\sum M^{*}_{x=L}=0\ (\circlearrowleft +)", sect(F, Mo, D, L + 1, R(L)))]
    eqs += [(rf"M^{{*}}(x={h:g})=0", sect(F, Mo, D, h - 1e-9, R(h))) for h in H]
    sol = lin_solve([e for _, e in eqs], unk)
    F = [(a, f.subs(sol)) for a, f in F]; Mo = [(a, m.subs(sol)) for a, m in Mo]
    pcs = []
    for p in real["pieces"]:
        Ms = sp.expand(sect(F, Mo, D, (p["a"] + p["b"]) / 2, x))
        pcs.append(dict(a=p["a"], b=p["b"], w=p["w"], de=Ms, th=sp.diff(Ms, x)))
    return dict(unk=unk, sol=sol, eqs=eqs, pieces=pcs, tab=tab, marks=mk)


# ───────────────────────── plotting ─────────────────────────
def curve(pcs, key, EIv, n=50):
    X, Y = [], []
    for p in pcs:
        xs = np.linspace(p["a"], p["b"], n)
        f = sp.lambdify(x, sp.sympify(p[key]).subs(EI, EIv), "numpy")
        X += list(xs); Y += list(np.broadcast_to(np.asarray(f(xs), dtype=float), xs.shape))
    return X, Y


def val(pcs, key, xe, EIv):
    for p in pcs:
        if p["a"] - 1e-9 <= xe <= p["b"] + 1e-9: return float(sp.N(sp.sympify(p[key]).subs({x: xe, EI: EIv})))


def draw_real(fig, row, P):
    A = dict(row=row, col=1); L = P["L"]
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(width=7, color="#444"),
                             hoverinfo="skip", showlegend=False), **A)
    if len(P["zones"]) > 1:
        for a, b, k in P["zones"]:
            fig.add_annotation(x=(a + b) / 2, y=-0.8, text=f"EI × {k:g}", showarrow=False, **A)
            if b < L - TOL: fig.add_vline(x=b, line_dash="dot", line_color="#999", **A)
    for t, xs in P["sup"]:
        if t == "Free Overhang": continue
        hinge = t == "Internal Hinge"
        fig.add_trace(go.Scatter(x=[xs], y=[0 if t in ("Fixed", "Internal Hinge") else -0.12], mode="markers+text",
                                 marker=dict(symbol=MK[t], size=12 if hinge else 20, color="white" if hinge else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")),
                                 text=[t], textposition="bottom center", hoverinfo="skip", showlegend=False), **A)
    wm = max([abs(l[k]) for l in P["loads"] if l["t"] in "UT" for k in ("w1", "w2")] + [1e-9])
    for l in P["loads"]:
        if l["t"] == "P":
            g = 1 if l["v"] >= 0 else -1
            fig.add_annotation(x=l["x"], y=0.05 * g, ax=0, ay=-55 * g, axref="pixel", ayref="pixel", showarrow=True,
                               arrowhead=2, arrowwidth=2, arrowcolor="crimson", text=f"{abs(l['v']):g} kN",
                               font=dict(color="crimson"), **A)
        elif l["t"] == "M":
            fig.add_annotation(x=l["x"], y=0.55, text=("↻ " if l["v"] > 0 else "↺ ") + f"{abs(l['v']):g} kN·m",
                               showarrow=False, font=dict(color="purple", size=14), **A)
        else:
            h1, h2 = l["w1"] / wm, l["w2"] / wm
            fig.add_trace(go.Scatter(x=[l["a"], l["a"], l["b"], l["b"]], y=[0, h1, h2, 0], fill="toself", mode="lines",
                                     line=dict(color="crimson", width=1), fillcolor="rgba(220,20,60,0.2)",
                                     hoverinfo="skip", showlegend=False), **A)
            txt = f"{l['w1']:g} kN/m" if l["t"] == "U" else f"{l['w1']:g} → {l['w2']:g} kN/m"
            fig.add_annotation(x=(l["a"] + l["b"]) / 2, y=max(h1, h2, 0) + 0.18, text=txt, showarrow=False,
                               font=dict(color="crimson"), **A)
    fig.update_yaxes(visible=False, range=[-1.4, 2.1], **A)


def beam_fig(P):
    fig = make_subplots(rows=1, cols=1); draw_real(fig, 1, P)
    fig.update_layout(height=320, margin=dict(t=30, b=10, l=10, r=10), title="Real beam")
    fig.update_xaxes(title="x (m)", range=[-0.05 * P["L"], 1.05 * P["L"]])
    return fig


def line(fig, row, X, Y, name, color, fill=True):
    fig.add_trace(go.Scatter(x=X, y=Y, name=name, line=dict(color=color), fill="tozeroy" if fill else None,
                             showlegend=False), row=row, col=1)


def aligned(P, real, conj, EIv, xs):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[.2, .27, .27, .26],
                        subplot_titles=("Real beam", "Conjugate beam loaded with M/EI", "Slope  θ(x) = V*(x)  [rad]",
                                        "Deflection  Δ(x) = M*(x)  [m, + up]"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "w", EIv); line(fig, 2, X, Y, "M/EI", "teal")
    fig.add_trace(go.Scatter(x=[0, P["L"]], y=[0, 0], mode="lines", line=dict(width=4, color="#444"),
                             showlegend=False, hoverinfo="skip"), row=2, col=1)
    for xm_, nm in conj["marks"]:
        fig.add_trace(go.Scatter(x=[xm_], y=[0], mode="markers+text", text=[nm], textposition="top center",
                                 marker=dict(symbol=MK[nm], size=14, color="white" if nm == "Internal Hinge" else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), showlegend=False,
                                 hoverinfo="skip"), row=2, col=1)
    X, Y = curve(conj["pieces"], "th", EIv); line(fig, 3, X, Y, "θ", "darkorange")
    X, Y = curve(conj["pieces"], "de", EIv); line(fig, 4, X, Y, "Δ", "royalblue")
    for r, k in ((3, "th"), (4, "de")):
        fig.add_trace(go.Scatter(x=[xs], y=[val(conj["pieces"], k, xs, EIv)], mode="markers",
                                 marker=dict(color="red", size=10), showlegend=False), row=r, col=1)
    for r in range(1, 5): fig.add_vline(x=xs, line_dash="dash", line_color="red", row=r, col=1)
    fig.update_xaxes(title="x (m)", row=4, col=1)
    fig.update_layout(height=980, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


def sm_fig(P, real):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[.25, .375, .375],
                        subplot_titles=("Real beam", "Shear force V(x) [kN]", "Bending moment M(x) [kN·m] (sagging +)"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "V", 1); line(fig, 2, X, Y, "V", "seagreen")
    X, Y = curve(real["pieces"], "M", 1); line(fig, 3, X, Y, "M", "firebrick")
    fig.update_xaxes(title="x (m)", row=3, col=1)
    fig.update_layout(height=820, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


# ───────────────────────── solution write-up ─────────────────────────
def pieces_latex(pcs, key, name):
    for p in pcs: st.latex(rf"{name}(x)={T(p[key])},\qquad {p['a']:g}\le x\le {p['b']:g}")


def eqs_latex(eqs, sol, unk):
    for lab, e in eqs: st.latex(rf"{lab}:\quad {T(sp.Eq(sp.expand(e), 0))}")
    st.markdown("**Solving the equations:**")
    for u in unk: st.latex(rf"{T(u)}={T(sp.simplify(sol[u]))}")


def solution(P, real, conj):
    L = P["L"]
    st.header("Step-by-Step Solution")
    st.subheader("Step 1 — Given data")
    st.latex(rf"L={L:g}\ \text{{m}}")
    for a, b, k in P["zones"]: st.latex(rf"EI_{{[{a:g},{b:g}]}}={k:g}\,EI")
    for t, xs in P["sup"]: st.latex(rf"\text{{{t}}}\ \text{{at}}\ x={xs:g}\ \text{{m}}")
    for l in P["loads"]:
        if l["t"] == "P": st.latex(rf"P={l['v']:g}\,\text{{kN at }}x={l['x']:g}\,\text{{m}}")
        elif l["t"] == "M": st.latex(rf"M_0={l['v']:g}\,\text{{kN·m (clockwise +) at }}x={l['x']:g}\,\text{{m}}")
        else: st.latex(rf"w:\ {l['w1']:g}\to{l['w2']:g}\,\text{{kN/m on }}[{l['a']:g},{l['b']:g}]")

    st.subheader("Step 2 — Real-beam reactions (statics)")
    st.latex(r"r=\sum(\text{reaction components}),\quad \text{equations}=3+c")
    eqs_latex(real["eqs"], real["sol"], real["unk"])

    st.subheader("Step 3 — Bending moment M(x) of the real beam")
    st.latex(r"M(x)=\sum R_i\,(x-x_i)-\sum P_j\,(x-x_j)-\int_0^x w(s)(x-s)\,ds+\sum M_{0}-\sum M_{r}")
    pieces_latex(real["pieces"], "M", "M")

    st.subheader("Step 4 — Real supports → conjugate supports")
    st.table(pd.DataFrame(conj["tab"], columns=["Real support", "x (m)", "Conjugate support", "Reason"]))
    st.latex(r"\theta(x)=V^{*}(x),\qquad \Delta(x)=M^{*}(x),\qquad w^{*}(x)=\frac{M(x)}{EI}\ (\text{upward if }M>0)")

    st.subheader("Step 5 — Conjugate (M/EI) loading")
    for p in real["pieces"]:
        st.latex(rf"w^{{*}}(x)=\frac{{M(x)}}{{{p['k']:g}\,EI}}={T(p['w'])},\qquad {p['a']:g}\le x\le {p['b']:g}")

    st.subheader("Step 6 — Conjugate-beam equilibrium")
    eqs_latex(conj["eqs"], conj["sol"], conj["unk"])

    st.subheader("Step 7 — Integration: θ(x) = V*(x) and Δ(x) = M*(x)")
    st.latex(r"V^{*}(x)=V^{*}(a)+\int_a^x w^{*}(s)\,ds,\qquad M^{*}(x)=M^{*}(a)+\int_a^x V^{*}(s)\,ds")
    for p in conj["pieces"]:
        a, b = p["a"], p["b"]; st.markdown(f"**Segment {a:g} ≤ x ≤ {b:g} m**")
        th0, de0 = p["th"].subs(x, a), p["de"].subs(x, a)
        st.latex(rf"\theta(x)=\underbrace{{{T(th0)}}}_{{\theta({a:g})}}+\int_{{{a:g}}}^{{x}}\left({T(p['w'].subs(x, s))}\right)ds={T(p['th'])}")
        st.latex(rf"\Delta(x)=\underbrace{{{T(de0)}}}_{{\Delta({a:g})}}+\int_{{{a:g}}}^{{x}}\left({T(p['th'].subs(x, s))}\right)ds={T(p['de'])}")

    st.subheader("Step 8 — Slope and deflection at key points")
    pcs = conj["pieces"]
    for i, bp in enumerate(P["bp"]):
        p = pcs[max(i - 1, 0)] if i == len(P["bp"]) - 1 or i > 0 else pcs[0]
        st.latex(rf"x={bp:g}:\quad \theta={T(sp.simplify(p['th'].subs(x, bp)))},\qquad \Delta={T(sp.simplify(p['de'].subs(x, bp)))}")
    st.caption("Values at a hinge are the left-hand limit (θ jumps at a real internal hinge). Δ < 0 means downward.")


# ───────────────────────── screens ─────────────────────────
if ss.screen == 1:
    st.title("👋 Hello & Welcome to the Conjugate Beam Solver")
    st.markdown("""
The **Conjugate Beam Method** turns a slope–deflection problem into a statics problem. You build an imaginary
*conjugate beam* of the same length, with transformed supports, and load it with the real beam's **M/EI** diagram.
Then the **shear** in the conjugate beam equals the real **slope** θ, and its **bending moment** equals the real **deflection** Δ.

This app guides you through drawing a beam, checking that it is statically determinate, and then walks you through a full textbook-style solution.
""")
    st.button("Next → Draw Your Beam", type="primary", on_click=go_to, args=(2,))

elif ss.screen == 2:
    st.title("✏️ Draw Your Beam")
    v, c = ss.ver, ss.cfg
    st.write("**Quick presets**")
    for col, name in zip(st.columns(4), PRESETS): col.button(name, on_click=set_preset, args=(name,), use_container_width=True)
    left, right = st.columns([1, 1.3])
    with left:
        L = st.number_input("Span L (m)", 0.5, 200.0, float(c["L"]), 0.5, key=f"L{v}")
        var = st.checkbox("Stepped / varying EI zones (default: constant EI)", c["var"], key=f"v{v}")
        z = c["z"]
        if var:
            st.caption("EI in each zone = k × EI. Zones must be contiguous from 0 to L.")
            z = st.data_editor(c["z"], num_rows="dynamic", key=f"z{v}", use_container_width=True)
        st.markdown("**Supports** (Pin r=2, Roller r=1, Fixed r=3, Guided r=2, Internal Hinge c=1, Free Overhang r=0)")
        sd = st.data_editor(c["s"], num_rows="dynamic", key=f"s{v}", use_container_width=True, column_config={
            "Type": st.column_config.SelectboxColumn("Type", options=list(SUP_R), required=True),
            "x": st.column_config.NumberColumn("x (m)")})
        st.markdown("**Loads** — P in kN (down +); w in kN/m (down +); M0 in kN·m (clockwise +). "
                    "Point loads/moments use `x_start` only.")
        ld = st.data_editor(c["l"], num_rows="dynamic", key=f"l{v}", use_container_width=True, column_config={
            "Type": st.column_config.SelectboxColumn("Type", options=[LP, LU, LT_, LM], required=True),
            "Value1": st.column_config.NumberColumn("P / w / w1 / M0"),
            "Value2": st.column_config.NumberColumn("w2 (trapezoid)")})
    with right:
        try:
            st.plotly_chart(beam_fig(parse(dict(L=L, var=var, z=z, s=sd, l=ld))), use_container_width=True)
        except Exception as e:
            st.warning(f"Fix the input to see the drawing: {e}")

    def solve_click():
        ss.cfg = dict(L=L, var=var, z=z if var else c["z"], s=sd, l=ld); ss.screen = 3; ss.show_sm = None
    st.button("Check Determinacy & Solve →", type="primary", on_click=solve_click)

else:
    st.title("🔍 Determinacy Check & Solution")
    st.button("← Edit beam", on_click=go_to, args=(2,))
    try:
        P = parse(ss.cfg)
    except Exception as e:
        st.error(f"Input problem: {e}"); st.stop()
    r = sum(SUP_R[t] for t, _ in P["sup"]); cc = sum(t == "Internal Hinge" for t, _ in P["sup"])
    st.markdown(f"**Reactions r = {r}**, equilibrium equations = 3 + c = 3 + {cc} = **{3 + cc}**")
    BAN = ("We cannot proceed to calculation: This beam is statically indeterminate (or unstable). "
           "The Conjugate Beam Method only applies to statically determinate beams.")
    if r != 3 + cc:
        st.error(BAN); st.caption("Indeterminate (r > 3 + c)." if r > 3 + cc else "Unstable (r < 3 + c).")
        st.plotly_chart(beam_fig(P), use_container_width=True); st.stop()
    try:
        real = solve_real(P); conj = solve_conj(P, real)
    except Unstable:
        st.error(BAN); st.caption("The reaction count matches, but the supports cannot hold the beam in equilibrium (geometrically unstable).")
        st.plotly_chart(beam_fig(P), use_container_width=True); st.stop()
    st.success("Statically Determinate — Proceeding to Calculation")

    st.header("Interactive Diagrams")
    c1, c2 = st.columns(2)
    EIv = c1.number_input("EI for plotting (kN·m²) — 1 shows values × 1/EI", 1e-6, 1e12, 1.0, format="%g")
    xs = c2.slider("x position (m)", 0.0, float(P["L"]), float(P["L"]) / 2, float(P["L"]) / 200)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"θ({xs:.2f} m) [rad]", f"{val(conj['pieces'], 'th', xs, EIv):.5g}")
    m2.metric(f"Δ({xs:.2f} m) [m]", f"{val(conj['pieces'], 'de', xs, EIv):.5g}")
    X, Y = curve(conj["pieces"], "de", EIv); i = int(np.argmax(np.abs(Y)))
    m3.metric("Max |Δ| [m]", f"{abs(Y[i]):.5g}", f"at x ≈ {X[i]:.2f} m")
    st.plotly_chart(aligned(P, real, conj, EIv, xs), use_container_width=True)

    solution(P, real, conj)

    st.divider()
    st.subheader("Would you like us to show the Shear and Moment Diagram of this beam?")
    b1, b2, _ = st.columns([1, 1, 6])
    b1.button("Yes", type="primary", on_click=lambda: ss.update(show_sm=True))
    b2.button("No", on_click=lambda: ss.update(show_sm=False))
    if ss.show_sm is False: st.info("No problem — you can edit the beam or try a preset any time.")
    if ss.show_sm:
        st.plotly_chart(sm_fig(P, real), use_container_width=True)
        st.markdown("**Shear force equations** (V = dM/dx)"); pieces_latex(real["pieces"], "V", "V")
        st.markdown("**Bending moment equations**"); pieces_latex(real["pieces"], "M", "M")
