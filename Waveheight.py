"""Wave growth calculator. Run: streamlit run wave_models_app.py
Tests: python wave_models_app.py --self-test
Install: pip install streamlit numpy matplotlib
"""
import csv
import io
import math
import sys
import numpy as np

G = 9.81
GAMMA = 0.55
KNOT = 0.514444
NM = 1852.0
BEAUFORT = [0, .9, 2.45, 4.4, 6.7, 9.35, 12.3, 15.5,
            18.95, 22.6, 26.45, 30.55, 33.5]
SMB = "Original SMB (1977)"
SPM = "Finite-depth SMB (SPM 1984)"
YV = "Young & Verhagen (1996)"
MODELS = [SMB, SPM]  # YV is always a separate reference, not a selectable model.


def uses_adjusted_wind(model):
    """Only finite-depth SPM 1984 uses the wind-stress factor Ua."""
    return model == SPM


def model_wind(model, U10):
    return 0.71 * U10**1.23 if uses_adjusted_wind(model) else U10


def coefficients(model, U, d):
    """Return height and period curve coefficients.
    Each curve is scale * [A*tanh(B*X**p/A)]**q.
    X = gF/U². For original SMB, A=1.
    U is the chosen model wind, not necessarily U10.
    """
    if U <= 0 or d <= 0:
        raise ValueError("Wind speed and growth depth must be positive.")
    if model == SMB:
        return (0.283*U**2/G, 1, .0125, .42, 1), (7.54*U/G, 1, .077, .25, 1)
    D = G*d/U**2
    if model == SPM:
        return (
            (0.283*U**2/G, math.tanh(.530*D**.75), .00565, .5, 1),
            (7.54*U/G, math.tanh(.833*D**.375), .0379, 1/3, 1),
        )
    if model == YV:
        return (
            (.241*U**2/G, math.tanh(.493*D**.75), .00313, .57, .87),
            (7.519*U/G, math.tanh(.331*D**1.01), .0005215, .73, .37),
        )
    raise ValueError("Unknown model.")


def curve(X, c):
    scale, A, B, p, q = c
    if X <= 0:
        return 0.0
    return scale * (A * math.tanh(B * X**p / A))**q


def inverse_curve(value, c):
    """Invert a monotonic curve. Infinity means its asymptote."""
    scale, A, B, p, q = c
    if value <= 0:
        return 0.0
    maximum = scale * A**q
    if value >= maximum:
        return math.inf
    ratio = (value/scale)**(1/q)/A
    if ratio >= 1:
        return math.inf
    return (A * math.atanh(ratio)/B)**(1/p)


def fetch_values(model, U, F, d):
    if U <= 0 or F <= 0:
        return 0.0, 0.0
    ch, ct = coefficients(model, U, d)
    X = G*F/U**2
    return curve(X, ch), curve(X, ct)


def log_smb_duration(U, L):
    # Original SMB minimum duration in hours, evaluated in log-space.
    return (math.log(.00183*U/G)
            + math.sqrt(.0161*L*L-.3692*L+2.2024) + .8798*L)


def minimum_duration(model, U, F, d):
    """Hours to reach a given equivalent fetch.
    For YV, use the original SMB duration law as an approximation.
    SPM always uses native eq. 3-41; output seconds divided by 3600.
    """
    if F <= 0:
        return 0.0
    if model == SPM:
        _, T = fetch_values(model, U, F, d)
        return 537*(U/G)*(G*T/U)**(7/3)/3600
    if math.isinf(F):
        return math.inf
    return math.exp(log_smb_duration(U, math.log(G*F/U**2)))


def equivalent_fetch(model, U, hours, d):
    """Equivalent fetch in metres; infinity denotes saturation."""
    if hours <= 0:
        return 0.0
    if model == SPM:
        _, ct = coefficients(model, U, d)
        T = U/G * (hours*3600*G/(537*U))**(3/7)
        X = inverse_curve(T, ct)
        return X*U**2/G
    target = math.log(hours)
    low, high = -50., 50.
    while log_smb_duration(U, low) > target:
        low *= 2
    while log_smb_duration(U, high) < target:
        high *= 2
    for _ in range(100):
        mid = (low+high)/2
        if log_smb_duration(U, mid) < target:
            low = mid
        else:
            high = mid
    return math.exp((low+high)/2)*U**2/G


def initial_duration(model, U, H0, d):
    if H0 <= 0:
        return 0.0
    ch, _ = coefficients(model, U, d)
    X = inverse_curve(H0, ch)
    if not math.isfinite(X):
        raise ValueError("Starting Hs must be below the model's limiting height.")
    return minimum_duration(model, U, X*U**2/G, d)


def duration_values(model, U, hours, d):
    F = equivalent_fetch(model, U, hours, d)
    H, T = fetch_values(model, U, F, d)
    return F, H, T


def calculate(model, U10, F, hours, d, H0=0.,
              breaking_depth=None):
    if breaking_depth is None:
        breaking_depth = d
    if not all(math.isfinite(x) for x in
               (U10, F, hours, d, H0, breaking_depth)):
        raise ValueError("Inputs must be finite.")
    if min(U10, F, d, breaking_depth) <= 0 or min(hours, H0) < 0:
        raise ValueError("Positive wind, fetch and depths required; duration and Hs₀ cannot be negative.")
    U = model_wind(model, U10)
    Hf, Tf = fetch_values(model, U, F, d)
    # Independent fetch-limited reference: always use actual U10, never Ua.
    Hyv, Tyv = fetch_values(YV, U10, F, d)
    Hb = GAMMA*breaking_depth
    if H0 > min(Hf, Hb):
        raise ValueError(f"Starting Hs exceeds the selected fetch or breaker limit ({min(Hf,Hb):.3f} m).")
    t0 = initial_duration(model, U, H0, d)
    Fe, Hd, Td = duration_values(model, U, hours+t0, d)
    H = min(Hf, Hd, Hb)
    T = min(Tf, Td)
    limit = ("Depth / breaker limited" if Hb <= min(Hf, Hd)
             else "Duration limited" if Hd <= Hf
             else "Fetch limited")
    return dict(U=U, Hf=Hf, Tf=Tf, Hb=Hb, Hd=Hd, Td=Td, H=H, T=T,
                t0=t0, te=hours+t0, Fe=Fe, H0=H0, limit=limit,
                Hyv=Hyv, Tyv=Tyv)


def chart_data(model, hours, d, result):
    t = np.unique(np.append(np.linspace(0, hours+1, 400), hours))
    hd = np.array([duration_values(model, result["U"], x+result["t0"],
                                    d)[1] for x in t])
    hf = np.full(t.shape, result["Hf"])
    hb = np.full(t.shape, result["Hb"])
    final = np.minimum(hd, np.minimum(hf, hb))
    return t, hd, hf, hb, final


def make_chart(model, hours, d, result):
    import matplotlib.pyplot as plt
    t, hd, hf, hb, final = chart_data(model, hours, d, result)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(t, hd, "--", label="Duration-only potential")
    ax.plot(t, hf, ":", label="Fetch limit")
    ax.plot(t, hb, "-.", label="Breaker limit")
    ax.plot(t, final, lw=3, color="navy", label="Final constrained Hs")
    ax.axhline(result["Hyv"], color="#9b269e", linestyle=(0, (6, 3)),
               linewidth=2.2, zorder=4,
               label=f"Young & Verhagen fetch Hs ({result['Hyv']:.2f} m)")
    if result["H0"] > 0:
        zero = [min(duration_values(model, result["U"], x, d)[1],
                    result["Hf"], result["Hb"]) for x in t]
        ax.plot(t, zero, "--", color="gray", label="Without starting Hs")
        ax.scatter(0, result["H0"], c="black", marker="D", s=65,
                   clip_on=False, zorder=6, label="Starting Hs")
    i = np.where(t == hours)[0][0]
    assert math.isclose(final[i], result["H"], abs_tol=1e-10)
    ax.scatter(hours, result["H"], c="red", s=75, zorder=7, label="Selected Hs")
    ax.axvline(hours, color="gray", ls="--", alpha=.5)
    ax.set(xlabel="Elapsed wind duration (hours)", ylabel="Significant wave height (m)",
           title=model, xlim=(0, hours+1), ylim=(0, None))
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def duration_label(model):
    if model == SPM:
        return "SPM 1984 native duration (Eq. 3-41; approximate)"
    if model == YV:
        return "Original SMB duration law (proxy)"
    return "Original SMB duration law"


def make_csv(model, U10, wind_value, wind_unit, fetch_value, fetch_unit,
             F, hours, d, breaking_depth, result):
    period = "Tp" if model == YV else "Ts" if model == SMB else "T (SPM)"
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Parameter", "Value", "Unit"])
    w.writerows([
        ("Wave model", model, ""),
        ("Duration formulation", duration_label(model), ""),
        ("Wind speed", wind_value, wind_unit),
        ("Wind speed converted", U10, "m/s"),
        ("Adjusted SPM wind", uses_adjusted_wind(model), ""),
        ("Adjusted model wind enabled", uses_adjusted_wind(model), ""),
        ("Wind stress factor Ua", 0.71*U10**1.23, "m/s"),
        ("Model wind speed", result["U"], "m/s"),
        ("Fetch", fetch_value, fetch_unit),
        ("Fetch converted", F, "m"),
        ("Water depth along fetch", d, "m"),
        ("Breaking depth", breaking_depth, "m"),
        ("Breaker index", GAMMA, ""),
        ("Wind duration", hours, "h"),
        ("Starting Hs", result["H0"], "m"),
        ("Equivalent initial duration", result["t0"], "h"),
        ("Effective duration", result["te"], "h"),
        ("Equivalent duration fetch", result["Fe"] if math.isfinite(result["Fe"]) else "Saturated", "m"),
        ("Fetch-limited Hs", result["Hf"], "m"),
        ("Duration-limited Hs", result["Hd"], "m"),
        ("Depth-limited Hs", result["Hb"], "m"),
        ("Final Hs", result["H"], "m"),
        ("Young & Verhagen fetch-limited Hs (reference only)", result["Hyv"], "m"),
        ("Young & Verhagen fetch-limited Tp (reference only)", result["Tyv"], "s"),
        (f"Fetch-limited {period}", result["Tf"], "s"),
        (f"Duration-limited {period}", result["Td"], "s"),
        (f"Final {period}", result["T"], "s"),
        ("Controlling limitation", result["limit"], ""),
    ])
    return out.getvalue()


def main():
    import streamlit as st
    import matplotlib.pyplot as plt
    st.set_page_config(page_title="Wave Growth Calculator", page_icon="🌊", layout="wide")
    st.title("Wave Growth Calculator")
    model = st.selectbox("Wave growth model", MODELS)
    if model == SPM:
        st.caption("Finite-depth SPM 1984 always uses adjusted wind speed Ua = 0.71 × U10^1.23.")
    else:
        st.caption("Original SMB uses unadjusted wind speed U10.")
    st.caption(f"Duration relationship: {duration_label(model)} (automatic)")
    st.caption("Wind inputs are assumed to represent U10. Young & Verhagen is always shown as an independent fetch-limited reference. All growth models are preliminary estimates.")
    c1, c2 = st.columns(2)
    with c1:
        wind_unit = st.selectbox("Wind speed units", ["knots", "Beaufort", "m/s"])
        if wind_unit == "Beaufort":
            wind_value = st.selectbox("Beaufort force", list(range(13)), index=6)
            U10 = BEAUFORT[wind_value]
            st.caption(f"Representative U10: {U10:.2f} m/s")
        else:
            wind_value = st.number_input(f"Wind speed ({wind_unit})", min_value=0., value=10., step=.5)
            U10 = wind_value*KNOT if wind_unit == "knots" else wind_value
    with c2:
        fetch_unit = st.selectbox("Fetch units", ["nautical miles", "km"])
        fetch_value = st.number_input(f"Fetch ({fetch_unit})", min_value=0., value=10., step=.5)
        F = fetch_value*(NM if fetch_unit == "nautical miles" else 1000)
    st.caption(f"Entered U10: {U10:.2f} m/s | Wind stress factor Ua: {0.71*U10**1.23:.2f} m/s | Selected model wind: {model_wind(model,U10):.2f} m/s")
    c3, c4 = st.columns(2)
    hours = c3.number_input("Wind duration (hours)", min_value=0., value=4., step=.5)
    d = c4.number_input("Representative water depth along fetch (m)", min_value=.01, value=3.5, step=.5)
    same = st.checkbox("Use same depth at breaking location", value=True)
    breaking_depth = d if same else st.number_input("Water depth at breaking location (m)", min_value=.01, value=3.5, step=.5)
    include_initial = st.checkbox("Include starting wave height", value=False)
    H0 = st.number_input("Starting significant wave height Hs₀ (m)", min_value=0., value=.1, step=.05, format="%.3f") if include_initial else 0.
    with st.expander("Methodology & assumptions"):
        st.markdown(r"""
*Original SMB (1977):* deep-water fetch curves using unadjusted
wind speed $U=U_{10}$. The equations use
$X=gF/U^2$, $H_s=0.283(U^2/g)\tanh(0.0125X^{0.42})$,
$T_s=7.54(U/g)\tanh(0.077X^{0.25})$.

*Finite-depth SMB (SPM 1984):* uses depth directly in the
height and period curves. It always uses the original SPM
wind-stress factor $U=U_A=0.71U_{10}^{1.23}$ for height, period,
duration and initial-height inversion.

*Young & Verhagen (1996):* an independent finite-depth, fetch-limited
reference, always displayed as a horizontal Hs line. It uses the entered
U10, effective fetch and representative depth along the fetch,
regardless of the adjusted wind used by finite-depth SPM. It is not a selectable model.
Its reference height is not duration-limited, is not modified by the
starting Hs or the separate breaker cap, and does not enter the final
SMB minimum calculation. Its associated period is peak period Tp, not Ts.

All curves use the form below with model-specific coefficients.
""")
        st.latex(r"Y=C[A\tanh(BX^p/A)]^q")
        st.markdown(r"Dimensionless depth: $D=gd/U^2$.")
        st.markdown("""
| Model | Quantity | C | A | B | p | q |
|---|---|---|---|---|---|---|
| SMB | Hs | 0.283 U²/g | 1 | 0.0125 | 0.42 | 1 |
| SMB | Ts | 7.54 U/g | 1 | 0.077 | 0.25 | 1 |
| SPM | Hs | 0.283 U²/g | tanh(0.530 D^0.75) | 0.00565 | 0.5 | 1 |
| SPM | T | 7.54 U/g | tanh(0.833 D^0.375) | 0.0379 | 1/3 | 1 |
| YV | Hs | 0.241 U²/g | tanh(0.493 D^0.75) | 0.00313 | 0.57 | 0.87 |
| YV | Tp | 7.519 U/g | tanh(0.331 D^1.01) | 0.0005215 | 0.73 | 0.37 |
""")
        st.markdown("Original SMB (1977) always uses its original fetch-based duration (hours), with L = ln(X):")
        st.latex(r"t_{\min}=0.00183\frac{U}{g}\exp[\sqrt{0.0161L^2-0.3692L+2.2024}+0.8798L]")
        st.markdown("Finite-depth SMB (SPM 1984) always uses its native period-based duration (Eq. 3-41, seconds converted to hours internally). No alternative duration law is selectable:")
        st.latex(r"t_{\min}=537\frac{U}{g}(gT/U)^{7/3}")
        st.markdown("Starting height is inverted on the selected growth curve to obtain equivalent initial duration.")
        st.latex(r"t_{\rm eff}=t_0+t_{\rm wind}")
        st.latex(r"H_s=\min(H_{s,f},H_{s,d}(t_{\rm eff}),0.55h_b)")
        st.markdown("The breaker cap is an additional assumption. No shoaling, refraction, diffraction, incoming swell, or wave decay is simulated. The growth depth should represent the fetch, not simply the local depth. Period is limited by fetch and duration, not transformed by the breaker cap. Constant wind and effective fetch are assumed.")
        st.markdown("References: SPM (1977), SPM (1984), equations 3-39 to 3-41; Young & Verhagen (1996), DOI 10.1016/S0378-3839(96)00006-3.")
    try:
        r = calculate(model, U10, F, hours, d, H0, breaking_depth)
    except (ValueError, OverflowError) as e:
        st.warning(str(e))
        return
    period = "Peak period Tp" if model == YV else "Significant period Ts" if model == SMB else "Wave period T (SPM)"
    st.header("Results")
    a,b,c = st.columns(3)
    a.metric("Final significant wave height", f"{r['H']:.2f} m")
    b.metric(period, f"{r['T']:.2f} s")
    c.metric("Controlling limitation", r["limit"])
    st.table({"Condition": ["Fetch limited", "Duration limited", "Breaker limited", "Final Hs"],
              "Hs (m)": [round(r[k],3) for k in ("Hf","Hd","Hb","H")]})
    st.metric("Young & Verhagen fetch-limited Hs (reference)", f"{r['Hyv']:.3f} m")
    st.caption("Independent fetch-limited prediction; not included in the selected SMB result.")
    st.write(f"Fetch-limited {period}: **{r['Tf']:.2f} s**")
    st.write(f"Duration-limited {period}: **{r['Td']:.2f} s**")
    fe = f"{r['Fe']/1000:.2f} km" if math.isfinite(r["Fe"]) else "Saturated (no finite equivalent fetch)"
    st.write(f"Equivalent duration fetch: **{fe}**")
    st.caption(f"Model wind: {r['U']:.2f} m/s | {duration_label(model)}")
    a,b,c,dcol = st.columns(4)
    a.metric("Starting Hs", f"{H0:.3f} m")
    b.metric("Equivalent initial duration", f"{r['t0']:.3f} h")
    c.metric("Actual duration", f"{hours:.2f} h")
    dcol.metric("Effective duration", f"{r['te']:.3f} h")
    st.header("Significant wave height versus duration")
    fig = make_chart(model, hours, d, r)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Elapsed time starts at zero and ends one hour beyond the selected duration. The purple dashed Young & Verhagen reference is constant for the entered wind, fetch and growth depth.")
    st.download_button("Download results as CSV",
        data=make_csv(model,U10,wind_value,wind_unit,fetch_value,fetch_unit,F,hours,d,breaking_depth,r),
        file_name="wave_model_results.csv", mime="text/csv")


def self_test():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Compare independently evaluated equations for the IJsselmeer example.
    expected = {SMB: .654387579789812, SPM: .4450584227777887}
    for model, value in expected.items():
        H, _ = fetch_values(model,9.010303,14400,3.5)
        assert math.isclose(H,value,rel_tol=1e-10)
    assert MODELS == [SMB, SPM]
    # Wind-speed treatment is fixed by model.
    u10 = 9.01
    ua = .71*u10**1.23
    assert model_wind(SMB, u10) == u10
    assert model_wind(YV, u10) == u10
    assert model_wind(SPM, u10) == ua
    for model, wind in ((SMB,u10),(SPM,ua)):
        r = calculate(model,u10,14400,1,3.5,.04)
        assert r["U"] == wind
        assert math.isclose(r["Hf"], fetch_values(model,wind,14400,3.5)[0])
        assert math.isclose(r["t0"], initial_duration(model,wind,.04,3.5))
        assert math.isclose(r["Hd"], duration_values(model,wind,1+r["t0"],3.5)[1])
    # Fixed duration relationships: independent reference examples.
    assert math.isclose(minimum_duration(SMB,9.01,14400,3.5), 2.1442133425197736, rel_tol=1e-10)
    assert math.isclose(minimum_duration(SPM,9.01,14400,3.5), 1.5141206743732352, rel_tol=1e-10)
    assert math.isclose(minimum_duration(SPM,9.01,14400,10), 1.827176897217694, rel_tol=1e-10)
    assert math.isclose(calculate(SPM,9.01,14400,1,3.5)["H"], .41529872436306026, rel_tol=1e-10)
    for model in [*MODELS, YV]:
        U = model_wind(model,9.01)
        H,T = fetch_values(model,U,14400,3.5)
        for F in (100.,14400.,50000.):
            dur = minimum_duration(model,U,F,3.5)
            back = equivalent_fetch(model,U,dur,3.5)
            assert math.isclose(back,F,rel_tol=1e-9)
        for fraction in (.01,.2,.9):
            H0=H*fraction
            r=calculate(model,9.01,14400,0,3.5,H0)
            assert math.isclose(r["H"],H0,rel_tol=1e-9)
        r=calculate(model,9.01,14400,5.333333,3.5,.04)
        t,hd,hf,hb,h=chart_data(model,5.333333,3.5,r)
        assert math.isclose(h[0],.04,abs_tol=1e-10)
        assert np.all(h<=hf) and np.all(h<=hb)
        assert np.all(np.diff(h)>=-1e-10)
        assert t[-1]==6.333333
        fig=make_chart(model,5.333333,3.5,r)
        fig.canvas.draw()
        yv_expected = fetch_values(YV, 9.01, 14400, 3.5)[0]
        assert math.isclose(r["Hyv"], yv_expected, rel_tol=1e-12)
        reference = [line for line in fig.axes[0].lines
                     if line.get_label().startswith("Young & Verhagen fetch Hs")]
        assert len(reference) == 1
        assert np.allclose(reference[0].get_ydata(), yv_expected)
        assert np.allclose(reference[0].get_xdata(), [0, 1])  # axes fraction
        assert math.isclose(r["H"], min(r["Hf"], r["Hd"], r["Hb"]))
        other = calculate(model,9.01,14400,0,3.5,0,
                          breaking_depth=.1)
        assert other["Hyv"] == r["Hyv"]
        assert other["H"] == 0
        plt.close(fig)
        data=make_csv(model,9.01,9.01,"m/s",14.4,"km",14400,5.333333,3.5,3.5,r)
        assert model in data and "Final Hs" in data
        rows = {row[0]: row[1] for row in csv.reader(io.StringIO(data))}
        assert rows["Duration formulation"] == duration_label(model)
        assert rows["Adjusted model wind enabled"] == str(uses_adjusted_wind(model))
        assert math.isclose(float(rows["Model wind speed"]), U)
        assert float(rows["Young & Verhagen fetch-limited Hs (reference only)"]) == yv_expected
        assert float(rows["Young & Verhagen fetch-limited Tp (reference only)"]) == r["Tyv"]
        try:
            calculate(model,9.01,14400,4,3.5,100)
            raise AssertionError("Invalid initial height accepted.")
        except ValueError:
            pass
    assert math.isinf(equivalent_fetch(SPM,9.01,100,3.5))
    assert fetch_values(YV,9.01,0,3.5)==(0,0)
    # Independent Young & Verhagen energy / frequency formulation.
    U=9.01; F=14400; d=3.5; X=G*F/U**2; D=G*d/U**2
    a=math.tanh(.493*D**.75); b=math.tanh(.331*D**1.01)
    e=.00364*(a*math.tanh(.00313*X**.57/a))**1.74
    nu=.133*(b*math.tanh(.0005215*X**.73/b))**(-.37)
    H,T=fetch_values(YV,U,F,d)
    assert math.isclose(H,4*math.sqrt(e)*U**2/G,rel_tol=.002)
    assert math.isclose(T,U/(G*nu),rel_tol=.002)
    print("All model, inversion, edge-case, chart and CSV tests passed.")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
