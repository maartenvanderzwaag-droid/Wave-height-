"""Wave growth calculator.

Run: streamlit run app.py
Tests: python app.py --self-test
Install: pip install streamlit numpy matplotlib
"""

import csv
import io
import math
import sys
import numpy as np


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

G = 9.81
GAMMA = 0.55
KNOT = 0.514444
NM = 1852.0

BEAUFORT = [
    0, 0.9, 2.45, 4.4, 6.7, 9.35, 12.3,
    15.5, 18.95, 22.6, 26.45, 30.55, 33.5
]

SMB = "Original SMB (1977)"
SPM = "Finite-depth SMB (SPM 1984)"
YV = "Young & Verhagen (1996)"

# Only SMB models can be selected.
# Young & Verhagen is always a separate reference.

MODELS = [SMB, SPM]


# --------------------------------------------------
# WIND SPEED
# --------------------------------------------------

def model_wind(model, U10, adjusted=False):

    if model == SPM and adjusted:
        return 0.71 * U10**1.23

    return U10


# --------------------------------------------------
# WAVE MODEL COEFFICIENTS
# --------------------------------------------------

def coefficients(model, U, d):
    """
    Return height and period curve coefficients.

    General equation:

    Y = C * [A * tanh(B * X**p / A)]**q

    X = gF/U²
    D = gd/U²
    """

    if U <= 0 or d <= 0:
        raise ValueError(
            "Wind speed and growth depth must be positive."
        )

    # ----------------------------------------------
    # ORIGINAL SMB
    # ----------------------------------------------

    if model == SMB:

        return (
            (0.283 * U**2 / G, 1, 0.0125, 0.42, 1),
            (7.54 * U / G, 1, 0.077, 0.25, 1)
        )

    D = G * d / U**2

    # ----------------------------------------------
    # FINITE-DEPTH SMB (SPM 1984)
    # ----------------------------------------------

    if model == SPM:

        return (
            (
                0.283 * U**2 / G,
                math.tanh(0.530 * D**0.75),
                0.00565,
                0.5,
                1
            ),

            (
                7.54 * U / G,
                math.tanh(0.833 * D**0.375),
                0.0379,
                1 / 3,
                1
            )
        )

    # ----------------------------------------------
    # YOUNG & VERHAGEN (1996)
    # ----------------------------------------------

    if model == YV:

        return (
            (
                0.241 * U**2 / G,
                math.tanh(0.493 * D**0.75),
                0.00313,
                0.57,
                0.87
            ),

            (
                7.519 * U / G,
                math.tanh(0.331 * D**1.01),
                0.0005215,
                0.73,
                0.37
            )
        )

    raise ValueError("Unknown model.")


# --------------------------------------------------
# GENERAL WAVE GROWTH CURVE
# --------------------------------------------------

def curve(X, c):

    scale, A, B, p, q = c

    if X <= 0:
        return 0.0

    return scale * (
        A * math.tanh(B * X**p / A)
    )**q


# --------------------------------------------------
# INVERSE WAVE GROWTH CURVE
# --------------------------------------------------

def inverse_curve(value, c):
    """
    Invert a monotonic wave growth curve.

    Infinity represents the limiting
    asymptotic wave condition.
    """

    scale, A, B, p, q = c

    if value <= 0:
        return 0.0

    maximum = scale * A**q

    if value >= maximum:
        return math.inf

    ratio = (value / scale)**(1 / q) / A

    if ratio >= 1:
        return math.inf

    return (
        A * math.atanh(ratio) / B
    )**(1 / p)


# --------------------------------------------------
# FETCH-LIMITED CONDITIONS
# --------------------------------------------------

def fetch_values(model, U, F, d):

    if U <= 0 or F <= 0:
        return 0.0, 0.0

    ch, ct = coefficients(model, U, d)

    X = G * F / U**2

    H = curve(X, ch)
    T = curve(X, ct)

    return H, T


# --------------------------------------------------
# ORIGINAL SMB DURATION RELATIONSHIP
# --------------------------------------------------

def log_smb_duration(U, L):
    """
    Logarithm of original SMB minimum duration
    in hours.

    L = ln(gF/U²)
    """

    return (
        math.log(0.00183 * U / G)
        + math.sqrt(
            0.0161 * L**2
            - 0.3692 * L
            + 2.2024
        )
        + 0.8798 * L
    )


# --------------------------------------------------
# MINIMUM WIND DURATION
# --------------------------------------------------

def minimum_duration(
    model,
    U,
    F,
    d,
    native_spm=True
):
    """
    Wind duration in hours required to reach
    a specified equivalent fetch.

    SPM uses its period-based duration relationship
    when native_spm is enabled.

    Otherwise, the original SMB duration relationship
    is used.
    """

    if F <= 0:
        return 0.0

    if model == SPM and native_spm:

        _, T = fetch_values(model, U, F, d)

        return (
            537
            * (U / G)
            * (G * T / U)**(7 / 3)
            / 3600
        )

    if math.isinf(F):
        return math.inf

    return math.exp(
        log_smb_duration(
            U,
            math.log(G * F / U**2)
        )
    )


# --------------------------------------------------
# EQUIVALENT FETCH FROM WIND DURATION
# --------------------------------------------------

def equivalent_fetch(
    model,
    U,
    hours,
    d,
    native_spm=True
):
    """
    Convert wind duration into equivalent fetch
    in metres.

    Infinity denotes saturated growth.
    """

    if hours <= 0:
        return 0.0

    # Native SPM duration relationship

    if model == SPM and native_spm:

        _, ct = coefficients(model, U, d)

        T = (
            U / G
            * (
                hours * 3600 * G
                / (537 * U)
            )**(3 / 7)
        )

        X = inverse_curve(T, ct)

        return X * U**2 / G

    # Original SMB numerical inversion

    target = math.log(hours)

    low = -50.0
    high = 50.0

    while log_smb_duration(U, low) > target:
        low *= 2

    while log_smb_duration(U, high) < target:
        high *= 2

    for _ in range(100):

        mid = (low + high) / 2

        if log_smb_duration(U, mid) < target:
            low = mid
        else:
            high = mid

    X = math.exp((low + high) / 2)

    return X * U**2 / G


# --------------------------------------------------
# STARTING WAVE HEIGHT
# --------------------------------------------------

def initial_duration(
    model,
    U,
    H0,
    d,
    native_spm=True
):
    """
    Calculate the equivalent initial wind duration
    corresponding to an existing significant
    wave height H0.
    """

    if H0 <= 0:
        return 0.0

    ch, _ = coefficients(model, U, d)

    X = inverse_curve(H0, ch)

    if not math.isfinite(X):

        raise ValueError(
            "Starting Hs must be below the "
            "model's limiting height."
        )

    initial_fetch = X * U**2 / G

    return minimum_duration(
        model,
        U,
        initial_fetch,
        d,
        native_spm
    )


# --------------------------------------------------
# DURATION-LIMITED WAVE CONDITIONS
# --------------------------------------------------

def duration_values(
    model,
    U,
    hours,
    d,
    native_spm=True
):

    F = equivalent_fetch(
        model,
        U,
        hours,
        d,
        native_spm
    )

    H, T = fetch_values(
        model,
        U,
        F,
        d
    )

    return F, H, T


# --------------------------------------------------
# FINAL WAVE CALCULATION
# --------------------------------------------------

def calculate(
    model,
    U10,
    F,
    hours,
    d,
    H0=0.0,
    breaking_depth=None,
    adjusted=False,
    native_spm=True
):

    if breaking_depth is None:
        breaking_depth = d

    if not all(
        math.isfinite(x)
        for x in (
            U10,
            F,
            hours,
            d,
            H0,
            breaking_depth
        )
    ):

        raise ValueError(
            "Inputs must be finite."
        )

    if (
        min(U10, F, d, breaking_depth) <= 0
        or min(hours, H0) < 0
    ):

        raise ValueError(
            "Positive wind, fetch and depths required. "
            "Duration and starting Hs cannot be negative."
        )

    # Selected SMB model wind speed

    U = model_wind(
        model,
        U10,
        adjusted
    )

    # Fetch-limited SMB conditions

    Hf, Tf = fetch_values(
        model,
        U,
        F,
        d
    )

    # ----------------------------------------------
    # INDEPENDENT YOUNG & VERHAGEN REFERENCE
    # ----------------------------------------------
    # Always uses actual U10.
    # Never uses adjusted SPM wind speed.
    # Not affected by duration or starting Hs.
    # Not affected by the separate breaker cap.
    # ----------------------------------------------

    Hyv, Tyv = fetch_values(
        YV,
        U10,
        F,
        d
    )

    # Depth-limited breaking height

    Hb = GAMMA * breaking_depth

    # Validate starting significant wave height

    if H0 > min(Hf, Hb):

        raise ValueError(
            f"Starting Hs exceeds the selected "
            f"fetch or breaker limit "
            f"({min(Hf, Hb):.3f} m)."
        )

    # Equivalent initial duration

    t0 = initial_duration(
        model,
        U,
        H0,
        d,
        native_spm
    )

    # Total effective wind duration

    effective_duration = hours + t0

    # Duration-limited SMB conditions

    Fe, Hd, Td = duration_values(
        model,
        U,
        effective_duration,
        d,
        native_spm
    )

    # Final constrained significant wave height
    # Young & Verhagen is NOT included in this minimum.

    H = min(Hf, Hd, Hb)

    # Final wave period

    T = min(Tf, Td)

    # Determine controlling limitation

    if Hb <= min(Hf, Hd):

        limit = "Depth / breaker limited"

    elif Hd <= Hf:

        limit = "Duration limited"

    else:

        limit = "Fetch limited"

    return {
        "U": U,
        "Hf": Hf,
        "Tf": Tf,
        "Hb": Hb,
        "Hd": Hd,
        "Td": Td,
        "H": H,
        "T": T,
        "t0": t0,
        "te": effective_duration,
        "Fe": Fe,
        "H0": H0,
        "limit": limit,
        "Hyv": Hyv,
        "Tyv": Tyv
    }


# --------------------------------------------------
# CHART DATA
# --------------------------------------------------

def chart_data(
    model,
    hours,
    d,
    result,
    native_spm=True
):

    # X-axis ends one hour after entered duration.
    # Selected duration is explicitly included.

    t = np.unique(
        np.append(
            np.linspace(0, hours + 1, 400),
            hours
        )
    )

    hd = np.array([

        duration_values(
            model,
            result["U"],
            x + result["t0"],
            d,
            native_spm
        )[1]

        for x in t

    ])

    hf = np.full(
        t.shape,
        result["Hf"]
    )

    hb = np.full(
        t.shape,
        result["Hb"]
    )

    final = np.minimum(
        hd,
        np.minimum(hf, hb)
    )

    return t, hd, hf, hb, final


# --------------------------------------------------
# GRAPH
# --------------------------------------------------

def make_chart(
    model,
    hours,
    d,
    result,
    native_spm=True
):

    import matplotlib.pyplot as plt

    t, hd, hf, hb, final = chart_data(
        model,
        hours,
        d,
        result,
        native_spm
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    # Duration-only potential

    ax.plot(
        t,
        hd,
        "--",
        label="Duration-only potential"
    )

    # Selected model fetch limit

    ax.plot(
        t,
        hf,
        ":",
        label="Fetch limit"
    )

    # Depth / breaker limit

    ax.plot(
        t,
        hb,
        "-.",
        label="Breaker limit"
    )

    # Final constrained wave height

    ax.plot(
        t,
        final,
        linewidth=3,
        color="navy",
        label="Final constrained Hs"
    )

    # ----------------------------------------------
    # YOUNG & VERHAGEN HORIZONTAL REFERENCE LINE
    # ----------------------------------------------

    ax.axhline(
        result["Hyv"],
        color="#9b269e",
        linestyle=(0, (6, 3)),
        linewidth=2.2,
        zorder=4,
        label=(
            f"Young & Verhagen fetch Hs "
            f"({result['Hyv']:.2f} m)"
        )
    )

    # ----------------------------------------------
    # ZERO STARTING HEIGHT COMPARISON
    # ----------------------------------------------

    if result["H0"] > 0:

        zero = [

            min(
                duration_values(
                    model,
                    result["U"],
                    x,
                    d,
                    native_spm
                )[1],

                result["Hf"],
                result["Hb"]
            )

            for x in t
        ]

        ax.plot(
            t,
            zero,
            "--",
            color="gray",
            label="Without starting Hs"
        )

        ax.scatter(
            0,
            result["H0"],
            c="black",
            marker="D",
            s=65,
            clip_on=False,
            zorder=6,
            label="Starting Hs"
        )

    # Selected duration marker

    i = np.where(t == hours)[0][0]

    assert math.isclose(
        final[i],
        result["H"],
        abs_tol=1e-10
    )

    ax.scatter(
        hours,
        result["H"],
        c="red",
        s=75,
        zorder=7,
        label="Selected Hs"
    )

    ax.axvline(
        hours,
        color="gray",
        linestyle="--",
        alpha=0.5
    )

    ax.set(
        xlabel="Elapsed wind duration (hours)",
        ylabel="Significant wave height (m)",
        title=model,
        xlim=(0, hours + 1),
        ylim=(0, None)
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        loc="best"
    )

    fig.tight_layout()

    return fig


# --------------------------------------------------
# DURATION METHODOLOGY LABEL
# --------------------------------------------------

def duration_label(model, native_spm):

    if model == SPM and native_spm:

        return (
            "SPM 1984 period-based (approximate)"
        )

    if model == YV or model == SPM:

        return (
            "Original SMB duration law (proxy)"
        )

    return "Original SMB duration law"


# --------------------------------------------------
# CSV EXPORT
# --------------------------------------------------

def make_csv(
    model,
    U10,
    wind_value,
    wind_unit,
    fetch_value,
    fetch_unit,
    F,
    hours,
    d,
    breaking_depth,
    adjusted,
    native_spm,
    result
):

    if model == YV:
        period = "Tp"
    elif model == SMB:
        period = "Ts"
    else:
        period = "T (SPM)"

    out = io.StringIO()

    w = csv.writer(out)

    w.writerow([
        "Parameter",
        "Value",
        "Unit"
    ])

    w.writerows([

        ("Wave model", model, ""),

        (
            "Duration formulation",
            duration_label(model, native_spm),
            ""
        ),

        (
            "Wind speed",
            wind_value,
            wind_unit
        ),

        (
            "Wind speed converted",
            U10,
            "m/s"
        ),

        (
            "Adjusted SPM wind",
            adjusted,
            ""
        ),

        (
            "Model wind speed",
            result["U"],
            "m/s"
        ),

        (
            "Fetch",
            fetch_value,
            fetch_unit
        ),

        (
            "Fetch converted",
            F,
            "m"
        ),

        (
            "Water depth along fetch",
            d,
            "m"
        ),

        (
            "Breaking depth",
            breaking_depth,
            "m"
        ),

        (
            "Breaker index",
            GAMMA,
            ""
        ),

        (
            "Wind duration",
            hours,
            "h"
        ),

        (
            "Starting Hs",
            result["H0"],
            "m"
        ),

        (
            "Equivalent initial duration",
            result["t0"],
            "h"
        ),

        (
            "Effective duration",
            result["te"],
            "h"
        ),

        (
            "Equivalent duration fetch",
            result["Fe"]
            if math.isfinite(result["Fe"])
            else "Saturated",
            "m"
        ),

        (
            "Fetch-limited Hs",
            result["Hf"],
            "m"
        ),

        (
            "Duration-limited Hs",
            result["Hd"],
            "m"
        ),

        (
            "Depth-limited Hs",
            result["Hb"],
            "m"
        ),

        (
            "Final Hs",
            result["H"],
            "m"
        ),

        (
            "Young & Verhagen fetch-limited Hs "
            "(reference only)",
            result["Hyv"],
            "m"
        ),

        (
            "Young & Verhagen fetch-limited Tp "
            "(reference only)",
            result["Tyv"],
            "s"
        ),

        (
            f"Fetch-limited {period}",
            result["Tf"],
            "s"
        ),

        (
            f"Duration-limited {period}",
            result["Td"],
            "s"
        ),

        (
            f"Final {period}",
            result["T"],
            "s"
        ),

        (
            "Controlling limitation",
            result["limit"],
            ""
        )

    ])

    return out.getvalue()


# --------------------------------------------------
# STREAMLIT APPLICATION
# --------------------------------------------------

def main():

    import streamlit as st
    import matplotlib.pyplot as plt

    st.set_page_config(
        page_title="Wave Growth Calculator",
        page_icon="🌊",
        layout="wide"
    )

    st.title(
        "SMB Wave Height Calculator"
    )

    st.write(
        "Calculate significant wave height and wave "
        "period using the original or finite-depth "
        "SMB formulation."
    )

    st.caption(
        "Young & Verhagen (1996) is always displayed "
        "as an independent fetch-limited reference."
    )

    # ----------------------------------------------
    # MODEL SELECTION
    # ----------------------------------------------

    st.header("Wave model")

    model = st.selectbox(
        "Select wave growth model",
        MODELS
    )

    adjusted = False
    native_spm = True

    if model == SPM:

        adjusted = st.checkbox(
            "Use SPM 1984 adjusted wind speed (Ua)",
            value=True
        )

        duration_method = st.selectbox(
            "Duration relationship",
            [
                "SPM 1984 (native)",
                "Original SMB (proxy)"
            ]
        )

        native_spm = (
            duration_method == "SPM 1984 (native)"
        )

    st.caption(
        "Wind inputs are assumed to represent U10. "
        "All growth models are preliminary estimates."
    )

    # ----------------------------------------------
    # INPUT CONDITIONS
    # ----------------------------------------------

    st.header("Input conditions")

    c1, c2 = st.columns(2)

    with c1:

        wind_unit = st.selectbox(
            "Wind speed units",
            [
                "knots",
                "Beaufort",
                "m/s"
            ]
        )

        if wind_unit == "Beaufort":

            wind_value = st.selectbox(
                "Beaufort force",
                list(range(13)),
                index=6
            )

            U10 = BEAUFORT[wind_value]

            st.caption(
                f"Representative U10: "
                f"{U10:.2f} m/s"
            )

        else:

            wind_value = st.number_input(
                f"Wind speed ({wind_unit})",
                min_value=0.0,
                value=10.0,
                step=0.5
            )

            if wind_unit == "knots":

                U10 = wind_value * KNOT

            else:

                U10 = wind_value

    with c2:

        fetch_unit = st.selectbox(
            "Fetch units",
            [
                "nautical miles",
                "km"
            ]
        )

        fetch_value = st.number_input(
            f"Fetch ({fetch_unit})",
            min_value=0.0,
            value=10.0,
            step=0.5
        )

        if fetch_unit == "nautical miles":

            F = fetch_value * NM

        else:

            F = fetch_value * 1000

    c3, c4 = st.columns(2)

    hours = c3.number_input(
        "Wind duration (hours)",
        min_value=0.0,
        value=4.0,
        step=0.5
    )

    d = c4.number_input(
        "Representative water depth along fetch (m)",
        min_value=0.01,
        value=3.5,
        step=0.5
    )

    # ----------------------------------------------
    # BREAKING DEPTH
    # ----------------------------------------------

    same = st.checkbox(
        "Use same depth at breaking location",
        value=True
    )

    if same:

        breaking_depth = d

    else:

        breaking_depth = st.number_input(
            "Water depth at breaking location (m)",
            min_value=0.01,
            value=3.5,
            step=0.5
        )

    # ----------------------------------------------
    # STARTING WAVE HEIGHT
    # ----------------------------------------------

    st.subheader(
        "Initial wave conditions"
    )

    include_initial = st.checkbox(
        "Include starting wave height",
        value=False
    )

    if include_initial:

        H0 = st.number_input(
            "Starting significant wave height Hs₀ (m)",
            min_value=0.0,
            value=0.1,
            step=0.05,
            format="%.3f"
        )

    else:

        H0 = 0.0

    # ----------------------------------------------
    # METHODOLOGY AND ASSUMPTIONS
    # ----------------------------------------------

    with st.expander(
        "ℹ️ Methodology & assumptions"
    ):

        st.subheader(
            "Original SMB (1977)"
        )

        st.markdown("""
        The original SMB method estimates significant
        wave height and significant wave period using
        deep-water fetch growth relationships.
        """)

        st.latex(
            r"X=\frac{gF}{U^2}"
        )

        st.latex(
            r"H_s=0.283\frac{U^2}{g}"
            r"\tanh(0.0125X^{0.42})"
        )

        st.latex(
            r"T_s=7.54\frac{U}{g}"
            r"\tanh(0.077X^{0.25})"
        )

        st.subheader(
            "Finite-depth SMB (SPM 1984)"
        )

        st.markdown("""
        The finite-depth formulation includes water
        depth directly in the wave growth equations.

        The original SPM adjusted wind speed may be
        used, or the entered U10 can be applied directly.
        """)

        st.latex(
            r"U_A=0.71U_{10}^{1.23}"
        )

        st.latex(
            r"D=\frac{gd}{U^2}"
        )

        st.latex(
            r"H_s=0.283\frac{U^2}{g}"
            r"\tanh(0.530D^{0.75})"
            r"\tanh\left["
            r"\frac{0.00565X^{0.5}}"
            r"{\tanh(0.530D^{0.75})}"
            r"\right]"
        )

        st.latex(
            r"T=7.54\frac{U}{g}"
            r"\tanh(0.833D^{0.375})"
            r"\tanh\left["
            r"\frac{0.0379X^{1/3}}"
            r"{\tanh(0.833D^{0.375})}"
            r"\right]"
        )

        st.subheader(
            "Young & Verhagen (1996)"
        )

        st.markdown("""
        Young & Verhagen is an empirical finite-depth
        wave growth formulation.

        It is always calculated independently and
        displayed in the graph as a purple dashed
        horizontal line.

        The Young & Verhagen reference uses:

        - Entered wind speed U10.
        - Effective fetch.
        - Representative water depth along the fetch.

        It is not affected by:

        - The selected SMB model.
        - SPM adjusted wind speed.
        - Wind duration.
        - Starting significant wave height.
        - The separate breaker-height cap.

        It does not participate in calculating the
        selected SMB model's final wave height.
        """)

        st.latex(
            r"X=\frac{gF}{U_{10}^2}"
        )

        st.latex(
            r"D=\frac{gd}{U_{10}^2}"
        )

        st.latex(
            r"A_H=\tanh(0.493D^{0.75})"
        )

        st.latex(
            r"H_{s,YV}=0.241\frac{U_{10}^2}{g}"
            r"\left["
            r"A_H\tanh\left("
            r"\frac{0.00313X^{0.57}}{A_H}"
            r"\right)"
            r"\right]^{0.87}"
        )

        st.latex(
            r"A_T=\tanh(0.331D^{1.01})"
        )

        st.latex(
            r"T_{p,YV}=7.519\frac{U_{10}}{g}"
            r"\left["
            r"A_T\tanh\left("
            r"\frac{0.0005215X^{0.73}}{A_T}"
            r"\right)"
            r"\right]^{0.37}"
        )

        st.markdown("""
        The Young & Verhagen period represents peak
        wave period Tp rather than significant wave
        period Ts.
        """)

        st.subheader(
            "Original SMB duration relationship"
        )

        st.latex(
            r"L=\ln(X)"
        )

        st.latex(
            r"t_{\min}=0.00183\frac{U}{g}"
            r"\exp\left["
            r"\sqrt{0.0161L^2-0.3692L+2.2024}"
            r"+0.8798L"
            r"\right]"
        )

        st.caption(
            "Duration expressed in hours."
        )

        st.subheader(
            "SPM duration relationship"
        )

        st.latex(
            r"t_{\min}=537\frac{U}{g}"
            r"\left(\frac{gT}{U}\right)^{7/3}"
        )

        st.caption(
            "Duration expressed in seconds and "
            "converted internally to hours."
        )

        st.subheader(
            "Starting significant wave height"
        )

        st.markdown("""
        The starting significant wave height is
        converted to an equivalent initial fetch.

        The equivalent initial fetch is subsequently
        converted to an equivalent wind duration.

        This initial duration is added to the
        actual entered duration.
        """)

        st.latex(
            r"t_{\mathrm{eff}}=t_0+t_{\mathrm{wind}}"
        )

        st.subheader(
            "Breaking limitation"
        )

        st.latex(
            r"H_{s,b}=0.55h_b"
        )

        st.subheader(
            "Final significant wave height"
        )

        st.latex(
            r"\boxed{"
            r"H_s=\min("
            r"H_{s,f},"
            r"H_{s,d}(t_{\mathrm{eff}}),"
            r"0.55h_b"
            r")}"
        )

        st.subheader(
            "Final wave period"
        )

        st.latex(
            r"T=\min(T_f,T_d)"
        )

        st.subheader(
            "Engineering assumptions"
        )

        st.markdown("""
        - Constant wind speed and direction.
        - Constant effective fetch.
        - Representative water depth along the fetch.
        - Fixed significant breaker index of 0.55.
        - Starting waves represented by an equivalent
          initial wind duration.
        - No modelling of wave decay.
        - No separate incoming swell calculations.
        - No shoaling, refraction or diffraction.
        - Wave period is not separately transformed
          for breaking or shallow-water effects.
        - Young & Verhagen is a fetch-limited reference,
          not a duration-limited prediction.

        This calculator is intended for preliminary
        engineering estimates rather than a complete
        coastal wave transformation analysis.
        """)

        st.subheader("References")

        st.markdown("""
        - Shore Protection Manual (1977).
        - Shore Protection Manual (1984),
          equations 3-39 through 3-41.
        - Young, I. R. and Verhagen, L. A. (1996).
          *The growth of fetch limited waves in water
          of finite depth. Part 1: Total energy
          and peak frequency.*
        """)

        st.markdown(
            "[Young & Verhagen paper]"
            "(https://doi.org/10.1016/"
            "S0378-3839(96)00006-3)"
        )

    # ----------------------------------------------
    # CALCULATE RESULTS
    # ----------------------------------------------

    try:

        r = calculate(
            model,
            U10,
            F,
            hours,
            d,
            H0,
            breaking_depth,
            adjusted,
            native_spm
        )

    except (ValueError, OverflowError) as e:

        st.warning(str(e))

        return

    if model == SMB:

        period = "Significant period Ts"

    else:

        period = "Wave period T (SPM)"

    # ----------------------------------------------
    # MAIN RESULTS
    # ----------------------------------------------

    st.header(
        "Results"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Final significant wave height",
        f"{r['H']:.2f} m"
    )

    b.metric(
        period,
        f"{r['T']:.2f} s"
    )

    c.metric(
        "Controlling limitation",
        r["limit"]
    )

    # ----------------------------------------------
    # WAVE HEIGHT LIMITATIONS
    # ----------------------------------------------

    st.subheader(
        "Wave height limitations"
    )

    st.table({

        "Condition": [

            "Fetch limited",
            "Duration limited",
            "Breaker limited",
            "Final Hs"

        ],

        "Hs (m)": [

            round(r["Hf"], 3),
            round(r["Hd"], 3),
            round(r["Hb"], 3),
            round(r["H"], 3)

        ]

    })

    # ----------------------------------------------
    # YOUNG & VERHAGEN RESULTS
    # ----------------------------------------------

    st.subheader(
        "Young & Verhagen reference"
    )

    y1, y2 = st.columns(2)

    y1.metric(
        "Young & Verhagen fetch-limited Hs",
        f"{r['Hyv']:.3f} m"
    )

    y2.metric(
        "Young & Verhagen peak period Tp",
        f"{r['Tyv']:.2f} s"
    )

    st.caption(
        "Independent fetch-limited prediction. "
        "Not included in the selected SMB result."
    )

    # ----------------------------------------------
    # WAVE PERIOD
    # ----------------------------------------------

    st.subheader(
        "Wave period"
    )

    st.write(
        f"Fetch-limited {period}: "
        f"**{r['Tf']:.2f} s**"
    )

    st.write(
        f"Duration-limited {period}: "
        f"**{r['Td']:.2f} s**"
    )

    st.write(
        f"Final {period}: "
        f"**{r['T']:.2f} s**"
    )

    if math.isfinite(r["Fe"]):

        fe = f"{r['Fe'] / 1000:.2f} km"

    else:

        fe = (
            "Saturated "
            "(no finite equivalent fetch)"
        )

    st.write(
        f"Equivalent duration fetch: **{fe}**"
    )

    st.caption(
        f"Model wind: {r['U']:.2f} m/s | "
        f"{duration_label(model, native_spm)}"
    )

    # ----------------------------------------------
    # STARTING WAVE CONDITIONS
    # ----------------------------------------------

    st.subheader(
        "Equivalent wind duration"
    )

    a, b, c, dcol = st.columns(4)

    a.metric(
        "Starting Hs",
        f"{H0:.3f} m"
    )

    b.metric(
        "Equivalent initial duration",
        f"{r['t0']:.3f} h"
    )

    c.metric(
        "Actual wind duration",
        f"{hours:.2f} h"
    )

    dcol.metric(
        "Effective wind duration",
        f"{r['te']:.3f} h"
    )

    # ----------------------------------------------
    # GRAPH
    # ----------------------------------------------

    st.header(
        "Significant wave height versus duration"
    )

    fig = make_chart(
        model,
        hours,
        d,
        r,
        native_spm
    )

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The x-axis starts at zero and ends one hour "
        "after the entered wind duration. "
        "The purple dashed Young & Verhagen line "
        "represents the independent fetch-limited "
        "significant wave height for the entered "
        "wind, fetch and water depth."
    )

    # ----------------------------------------------
    # CSV DOWNLOAD
    # ----------------------------------------------

    st.header(
        "Export results"
    )

    csv_data = make_csv(
        model,
        U10,
        wind_value,
        wind_unit,
        fetch_value,
        fetch_unit,
        F,
        hours,
        d,
        breaking_depth,
        adjusted,
        native_spm,
        r
    )

    st.download_button(
        label="Download results as CSV",
        data=csv_data,
        file_name="wave_model_results.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# NUMERICAL SELF-TESTS
# --------------------------------------------------

def self_test():

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # ----------------------------------------------
    # REFERENCE NUMERICAL CALCULATIONS
    # ----------------------------------------------

    expected = {

        SMB: 0.654387579789812,

        SPM: 0.4450584227777887

    }

    for model, value in expected.items():

        H, _ = fetch_values(
            model,
            9.010303,
            14400,
            3.5
        )

        assert math.isclose(
            H,
            value,
            rel_tol=1e-10
        )

    # Verify YV is not selectable.

    assert MODELS == [SMB, SPM]

    # ----------------------------------------------
    # TEST MODEL FORMULATIONS
    # ----------------------------------------------

    for model in [*MODELS, YV]:

        adjusted_options = (
            [False, True]
            if model == SPM
            else [False]
        )

        native_options = (
            [False, True]
            if model == SPM
            else [True]
        )

        for adjusted in adjusted_options:

            for native in native_options:

                U = model_wind(
                    model,
                    9.01,
                    adjusted
                )

                H, T = fetch_values(
                    model,
                    U,
                    14400,
                    3.5
                )

                # Equivalent fetch inversion

                for F in (
                    100.0,
                    14400.0,
                    50000.0
                ):

                    dur = minimum_duration(
                        model,
                        U,
                        F,
                        3.5,
                        native
                    )

                    back = equivalent_fetch(
                        model,
                        U,
                        dur,
                        3.5,
                        native
                    )

                    assert math.isclose(
                        back,
                        F,
                        rel_tol=1e-9
                    )

                # Initial height at zero elapsed time

                for fraction in (
                    0.01,
                    0.2,
                    0.9
                ):

                    H0 = H * fraction

                    r = calculate(
                        model,
                        9.01,
                        14400,
                        0,
                        3.5,
                        H0,
                        adjusted=adjusted,
                        native_spm=native
                    )

                    assert math.isclose(
                        r["H"],
                        H0,
                        rel_tol=1e-9
                    )

                # Standard test calculation

                r = calculate(
                    model,
                    9.01,
                    14400,
                    5.333333,
                    3.5,
                    0.04,
                    adjusted=adjusted,
                    native_spm=native
                )

                t, hd, hf, hb, h = chart_data(
                    model,
                    5.333333,
                    3.5,
                    r,
                    native
                )

                assert math.isclose(
                    h[0],
                    0.04,
                    abs_tol=1e-10
                )

                assert np.all(h <= hf)
                assert np.all(h <= hb)

                assert np.all(
                    np.diff(h) >= -1e-10
                )

                assert t[-1] == 6.333333

                # ----------------------------------
                # GRAPH TEST
                # ----------------------------------

                fig = make_chart(
                    model,
                    5.333333,
                    3.5,
                    r,
                    native
                )

                fig.canvas.draw()

                yv_expected = fetch_values(
                    YV,
                    9.01,
                    14400,
                    3.5
                )[0]

                assert math.isclose(
                    r["Hyv"],
                    yv_expected,
                    rel_tol=1e-12
                )

                reference = [

                    line

                    for line in fig.axes[0].lines

                    if line.get_label().startswith(
                        "Young & Verhagen fetch Hs"
                    )
                ]

                # Exactly one YV reference line

                assert len(reference) == 1

                # Reference must remain horizontal

                assert np.allclose(
                    reference[0].get_ydata(),
                    yv_expected
                )

                assert np.allclose(
                    reference[0].get_xdata(),
                    [0, 1]
                )

                # YV must not affect final SMB result

                assert math.isclose(
                    r["H"],
                    min(
                        r["Hf"],
                        r["Hd"],
                        r["Hb"]
                    )
                )

                other = calculate(
                    model,
                    9.01,
                    14400,
                    0,
                    3.5,
                    0,
                    breaking_depth=0.1,
                    adjusted=adjusted,
                    native_spm=native
                )

                assert other["Hyv"] == r["Hyv"]

                assert other["H"] == 0

                plt.close(fig)

                # ----------------------------------
                # CSV TEST
                # ----------------------------------

                data = make_csv(
                    model,
                    9.01,
                    9.01,
                    "m/s",
                    14.4,
                    "km",
                    14400,
                    5.333333,
                    3.5,
                    3.5,
                    adjusted,
                    native,
                    r
                )

                assert model in data

                assert "Final Hs" in data

                rows = {

                    row[0]: row[1]

                    for row in csv.reader(
                        io.StringIO(data)
                    )

                }

                assert float(
                    rows[
                        "Young & Verhagen fetch-limited "
                        "Hs (reference only)"
                    ]
                ) == yv_expected

                assert float(
                    rows[
                        "Young & Verhagen fetch-limited "
                        "Tp (reference only)"
                    ]
                ) == r["Tyv"]

                # Invalid starting wave height

                try:

                    calculate(
                        model,
                        9.01,
                        14400,
                        4,
                        3.5,
                        100
                    )

                    raise AssertionError(
                        "Invalid initial height accepted."
                    )

                except ValueError:

                    pass

    # ----------------------------------------------
    # SATURATION AND ZERO FETCH
    # ----------------------------------------------

    assert math.isinf(

        equivalent_fetch(
            SPM,
            9.01,
            100,
            3.5,
            True
        )
    )

    assert fetch_values(
        YV,
        9.01,
        0,
        3.5
    ) == (0, 0)

    # ----------------------------------------------
    # INDEPENDENT YOUNG & VERHAGEN FORMULATION TEST
    # ----------------------------------------------

    U = 9.01
    F = 14400
    d = 3.5

    X = G * F / U**2
    D = G * d / U**2

    a = math.tanh(
        0.493 * D**0.75
    )

    b = math.tanh(
        0.331 * D**1.01
    )

    e = 0.00364 * (
        a * math.tanh(
            0.00313 * X**0.57 / a
        )
    )**1.74

    nu = 0.133 * (
        b * math.tanh(
            0.0005215 * X**0.73 / b
        )
    )**(-0.37)

    H, T = fetch_values(
        YV,
        U,
        F,
        d
    )

    assert math.isclose(
        H,
        4 * math.sqrt(e) * U**2 / G,
        rel_tol=0.002
    )

    assert math.isclose(
        T,
        U / (G * nu),
        rel_tol=0.002
    )

    print(
        "All model, inversion, edge-case, "
        "chart and CSV tests passed."
    )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    if "--self-test" in sys.argv:

        self_test()

    else:

        main()
