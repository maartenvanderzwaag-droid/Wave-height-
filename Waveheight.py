
import csv
import io
import math
import sys
import numpy as np

# --------------------------------------------------
# CONSTANTS AND MODEL SELECTION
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

MODELS = [SMB, SPM, YV]


# --------------------------------------------------
# WIND SPEED ADJUSTMENT
# --------------------------------------------------

def model_wind(model, U10, adjusted=False):

    if model == SPM and adjusted:

        return 0.71 * U10**1.23

    return U10


# --------------------------------------------------
# MODEL COEFFICIENTS
# --------------------------------------------------

def coefficients(model, U, d):
    """
    Return model-specific coefficients for wave height
    and wave period.

    General equation:

    Y = C * [A * tanh(B * X**p / A)]**q

    X = gF/U²
    D = gd/U²

    Each coefficient tuple contains:
    C, A, B, p, q
    """

    if U <= 0 or d <= 0:

        raise ValueError(
            "Wind speed and growth depth must be positive."
        )

    # ORIGINAL SMB 1977

    if model == SMB:

        return (
            (
                0.283 * U**2 / G,
                1.0,
                0.0125,
                0.42,
                1.0
            ),
            (
                7.54 * U / G,
                1.0,
                0.077,
                0.25,
                1.0
            )
        )

    D = G * d / U**2

    # FINITE-DEPTH SMB 1984

    if model == SPM:

        return (
            (
                0.283 * U**2 / G,
                math.tanh(0.530 * D**0.75),
                0.00565,
                0.5,
                1.0
            ),
            (
                7.54 * U / G,
                math.tanh(0.833 * D**0.375),
                0.0379,
                1.0 / 3.0,
                1.0
            )
        )

    # YOUNG & VERHAGEN 1996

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

    raise ValueError("Unknown wave model.")


# --------------------------------------------------
# GENERAL WAVE GROWTH FUNCTION
# --------------------------------------------------

def curve(X, c):

    scale, A, B, p, q = c

    if X <= 0:

        return 0.0

    return (
        scale
        * (
            A * math.tanh(
                B * X**p / A
            )
        )**q
    )


# --------------------------------------------------
# INVERSE WAVE GROWTH FUNCTION
# --------------------------------------------------

def inverse_curve(value, c):
    """
    Invert the selected wave growth relationship.

    Returns equivalent dimensionless fetch.

    Infinity indicates that the limiting height
    or period has been reached.
    """

    scale, A, B, p, q = c

    if value <= 0:

        return 0.0

    maximum = scale * A**q

    if value >= maximum:

        return math.inf

    ratio = (
        (value / scale)**(1.0 / q)
        / A
    )

    if ratio >= 1.0:

        return math.inf

    return (
        A * math.atanh(ratio) / B
    )**(1.0 / p)


# --------------------------------------------------
# FETCH-LIMITED WAVE HEIGHT AND PERIOD
# --------------------------------------------------

def fetch_values(model, U, F, d):

    if U <= 0 or F <= 0:

        return 0.0, 0.0

    ch, ct = coefficients(
        model,
        U,
        d
    )

    X = G * F / U**2

    Hs = curve(X, ch)
    T = curve(X, ct)

    return Hs, T


# --------------------------------------------------
# ORIGINAL SMB DURATION RELATIONSHIP
# --------------------------------------------------

def log_smb_duration(U, L):
    """
    Logarithm of original SMB minimum duration,
    expressed in hours.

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
    Minimum wind duration in hours.

    Original SMB:
        Original SMB duration equation.

    Finite-depth SMB:
        Native SPM 1984 duration equation, or
        original SMB duration equation as a proxy.

    Young & Verhagen:
        Original SMB duration equation as a proxy.
    """

    if F <= 0:

        return 0.0

    # Native SPM 1984 duration equation.
    # Convert seconds to hours.

    if model == SPM and native_spm:

        _, T = fetch_values(
            model,
            U,
            F,
            d
        )

        return (

            537

            * (U / G)

            * (G * T / U)**(7.0 / 3.0)

            / 3600.0

        )

    # Original SMB duration equation.

    if math.isinf(F):

        return math.inf

    X = G * F / U**2

    return math.exp(
        log_smb_duration(
            U,
            math.log(X)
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
    Returns equivalent fetch in metres.

    Infinity means that the native SPM duration
    relationship has reached its asymptotic limit.
    """

    if hours <= 0:

        return 0.0

    # Native SPM 1984 inversion.

    if model == SPM and native_spm:

        _, ct = coefficients(
            model,
            U,
            d
        )

        T = (

            U / G

            * (
                hours * 3600.0 * G
                / (537.0 * U)
            )**(3.0 / 7.0)

        )

        X = inverse_curve(T, ct)

        return X * U**2 / G

    # Original SMB duration inversion.

    target = math.log(hours)

    low = -50.0
    high = 50.0

    while log_smb_duration(U, low) > target:

        low *= 2.0

    while log_smb_duration(U, high) < target:

        high *= 2.0

    for _ in range(100):

        mid = (low + high) / 2.0

        if log_smb_duration(U, mid) < target:

            low = mid

        else:

            high = mid

    X = math.exp(
        (low + high) / 2.0
    )

    return X * U**2 / G


# --------------------------------------------------
# EQUIVALENT INITIAL WIND DURATION
# --------------------------------------------------

def initial_duration(
    model,
    U,
    H0,
    d,
    native_spm=True
):
    """
    Convert the starting significant wave height
    into an equivalent initial wind duration.
    """

    if H0 <= 0:

        return 0.0

    ch, _ = coefficients(
        model,
        U,
        d
    )

    X = inverse_curve(H0, ch)

    if not math.isfinite(X):

        raise ValueError(
            "Starting Hs must be below the "
            "model's limiting wave height."
        )

    F0 = X * U**2 / G

    return minimum_duration(
        model,
        U,
        F0,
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
# FINAL WAVE CALCULATIONS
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

    inputs = (
        U10,
        F,
        hours,
        d,
        H0,
        breaking_depth
    )

    if not all(
        math.isfinite(x) for x in inputs
    ):

        raise ValueError(
            "All inputs must be finite."
        )

    if (
        min(U10, F, d, breaking_depth) <= 0
        or min(hours, H0) < 0
    ):

        raise ValueError(
            "Positive wind, fetch and depths required. "
            "Duration and starting Hs cannot be negative."
        )

    # Model wind speed.

    U = model_wind(
        model,
        U10,
        adjusted
    )

    # Fetch-limited conditions.

    Hf, Tf = fetch_values(
        model,
        U,
        F,
        d
    )

    # Additional breaking-height limit.

    Hb = GAMMA * breaking_depth

    # Validate starting wave height.

    if H0 > min(Hf, Hb):

        raise ValueError(
            f"Starting Hs exceeds the selected "
            f"fetch or breaker limit "
            f"({min(Hf, Hb):.3f} m)."
        )

    # Calculate equivalent initial duration.

    t0 = initial_duration(
        model,
        U,
        H0,
        d,
        native_spm
    )

    # Effective wind duration.

    te = hours + t0

    # Duration-limited conditions.

    Fe, Hd, Td = duration_values(
        model,
        U,
        te,
        d,
        native_spm
    )

    # Final significant wave height.

    H = min(Hf, Hd, Hb)

    # Final wave period.

    T = min(Tf, Td)

    # Determine controlling condition.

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
        "te": te,

        "Fe": Fe,
        "H0": H0,

        "limit": limit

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

    # Start at zero and end one hour after
    # the specified wind duration.

    t = np.unique(

        np.append(

            np.linspace(
                0.0,
                hours + 1.0,
                400
            ),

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

        np.minimum(
            hf,
            hb
        )

    )

    return t, hd, hf, hb, final


# --------------------------------------------------
# CREATE WAVE HEIGHT GRAPH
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

    ax.plot(

        t,
        hd,

        linestyle="--",

        label="Duration-only potential"

    )

    ax.plot(

        t,
        hf,

        linestyle=":",

        label="Fetch limit"

    )

    ax.plot(

        t,
        hb,

        linestyle="-.",

        label="Breaker limit"

    )

    ax.plot(

        t,
        final,

        linewidth=3,

        color="navy",

        label="Final constrained Hs"

    )

    # Comparison without starting waves.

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

            linestyle="--",

            color="gray",

            label="Without starting Hs"

        )

        ax.scatter(

            0,
            result["H0"],

            color="purple",

            marker="D",

            s=65,

            clip_on=False,

            zorder=6,

            label="Starting Hs"

        )

    # Check that selected graph point equals result.

    i = np.where(
        t == hours
    )[0][0]

    assert math.isclose(

        final[i],

        result["H"],

        abs_tol=1e-10

    )

    ax.scatter(

        hours,
        result["H"],

        color="red",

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

    ax.set_xlabel(
        "Elapsed wind duration (hours)"
    )

    ax.set_ylabel(
        "Significant wave height (m)"
    )

    ax.set_title(model)

    ax.set_xlim(
        0,
        hours + 1
    )

    ax.set_ylim(
        bottom=0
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
# DURATION FORMULATION DESCRIPTION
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

        ("Wind speed converted", U10, "m/s"),

        ("Adjusted SPM wind", adjusted, ""),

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

        ("Fetch converted", F, "m"),

        ("Water depth along fetch", d, "m"),

        ("Breaking depth", breaking_depth, "m"),

        ("Breaker index", GAMMA, ""),

        ("Wind duration", hours, "h"),

        ("Starting Hs", result["H0"], "m"),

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

        ("Fetch-limited Hs", result["Hf"], "m"),

        ("Duration-limited Hs", result["Hd"], "m"),

        ("Depth-limited Hs", result["Hb"], "m"),

        ("Final Hs", result["H"], "m"),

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

    st.title("Wave Growth Calculator")

    st.write(
        "Calculate significant wave height and wave "
        "period using three selectable wave growth models."
    )

    # --------------------------------------------------
    # MODEL SELECTION
    # --------------------------------------------------

    st.header("Wave growth model")

    model = st.selectbox(

        "Select calculation model",

        MODELS,

        index=0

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

    if model == YV:

        st.info(

            "Young & Verhagen calculates peak period Tp. "
            "Duration and starting wave height use the "
            "original SMB equivalent-fetch relationship "
            "as a modelling approximation."

        )

    st.caption(

        "Wind inputs are assumed to represent U10. "
        "All growth models are preliminary estimates."

    )

    # --------------------------------------------------
    # INPUT CONDITIONS
    # --------------------------------------------------

    st.header("Input conditions")

    c1, c2 = st.columns(2)

    with c1:

        wind_unit = st.selectbox(

            "Wind speed units",

            ["knots", "Beaufort", "m/s"],

            index=0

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

            U10 = (

                wind_value * KNOT

                if wind_unit == "knots"

                else wind_value

            )

    with c2:

        fetch_unit = st.selectbox(

            "Fetch units",

            ["nautical miles", "km"],

            index=0

        )

        fetch_value = st.number_input(

            f"Fetch ({fetch_unit})",

            min_value=0.0,

            value=10.0,

            step=0.5

        )

        F = fetch_value * (

            NM

            if fetch_unit == "nautical miles"

            else 1000.0

        )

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

    # --------------------------------------------------
    # BREAKING DEPTH
    # --------------------------------------------------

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

    st.caption(

        f"Significant breaker index: {GAMMA:.2f}"

    )

    # --------------------------------------------------
    # STARTING WAVE HEIGHT
    # --------------------------------------------------

    st.subheader("Initial wave conditions")

    include_initial = st.checkbox(

        "Include starting wave height",

        value=False

    )

    H0 = 0.0

    if include_initial:

        H0 = st.number_input(

            "Starting significant wave height Hs₀ (m)",

            min_value=0.0,

            value=0.1,

            step=0.05,

            format="%.3f"

        )

    # --------------------------------------------------
    # METHODOLOGY
    # --------------------------------------------------

    with st.expander("Methodology & assumptions"):

        st.markdown(r"""
### Original SMB (1977)

Deep-water wave growth equations:

$$
H_s =
0.283\frac{U^2}{g}
\tanh(0.0125X^{0.42})
$$

$$
T_s =
7.54\frac{U}{g}
\tanh(0.077X^{0.25})
$$

### Finite-depth SMB (SPM 1984)

Water depth is included directly in the
wave growth equations.

$$
H_s =
0.283\frac{U^2}{g}
A_H\tanh\left(\frac{B_H}{A_H}\right)
$$

$$
A_H=\tanh(0.530D^{0.75})
$$

$$
B_H=0.00565X^{0.5}
$$

$$
T =
7.54\frac{U}{g}
A_T\tanh\left(\frac{B_T}{A_T}\right)
$$

$$
A_T=\tanh(0.833D^{0.375})
$$

$$
B_T=0.0379X^{1/3}
$$

The optional SPM adjusted wind speed is:

$$
U_A=0.71U_{10}^{1.23}
$$

### Young & Verhagen (1996)

Finite-depth significant wave height:

$$
H_s=
0.241\frac{U_{10}^2}{g}
\left[
A_H\tanh\left(\frac{B_H}{A_H}\right)
\right]^{0.87}
$$

$$
A_H=\tanh(0.493D^{0.75})
$$

$$
B_H=0.00313X^{0.57}
$$

Peak wave period:

$$
T_p=
7.519\frac{U_{10}}{g}
\left[
A_T\tanh\left(\frac{B_T}{A_T}\right)
\right]^{0.37}
$$

$$
A_T=\tanh(0.331D^{1.01})
$$

$$
B_T=0.0005215X^{0.73}
$$

### Dimensionless depth and fetch

$$
X=\frac{gF}{U^2}
$$

$$
D=\frac{gd}{U^2}
$$

### Original SMB duration relationship

Duration is expressed in hours:

$$
t_{\min} =
0.00183\frac{U}{g}
\exp\left[
\sqrt{0.0161L^2-0.3692L+2.2024}
+0.8798L
\right]
$$

$$
L=\ln X
$$

### SPM 1984 duration relationship

Duration is expressed in seconds, then converted
to hours internally:

$$
t_{\min}=537\frac{U}{g}
\left(\frac{gT}{U}\right)^{7/3}
$$

Young & Verhagen uses the original SMB duration
relationship as an approximation.

### Starting wave height

The selected wave growth curve is inverted to calculate
equivalent initial wind duration.

$$
t_{\mathrm{eff}}=t_0+t_{\mathrm{wind}}
$$

### Breaking height limitation

$$
H_{s,b}=0.55h_b
$$

### Final significant wave height

$$
H_s=\min(H_{s,f},H_{s,d},H_{s,b})
$$

### Final wave period

$$
T=\min(T_f,T_d)
$$

### Assumptions and limitations

- Wind speed and direction are constant.
- Fetch is represented by an effective distance.
- Growth depth represents the average depth along the fetch.
- The breaking depth may be specified separately.
- The significant breaker index is fixed at 0.55.
- Starting waves are assumed compatible with the wind.
- Young & Verhagen uses an approximate SMB duration law.
- Peak period Tp is not equivalent to significant period Ts.
- No separate shoaling, refraction or diffraction is calculated.
- Incoming swell and physical wave decay are not modelled.
- Wave period is not transformed by the breaker limit.

### References

- Shore Protection Manual (1977).
- Shore Protection Manual (1984), equations 3-39 to 3-41.
- Young & Verhagen (1996), The growth of fetch limited
  waves in water of finite depth.
- DOI: 10.1016/S0378-3839(96)00006-3.
""")

    # --------------------------------------------------
    # CALCULATE WAVE CONDITIONS
    # --------------------------------------------------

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

    except (ValueError, OverflowError) as error:

        st.warning(str(error))

        return

    # --------------------------------------------------
    # PERIOD DEFINITION
    # --------------------------------------------------

    if model == YV:

        period = "Peak period Tp"

    elif model == SMB:

        period = "Significant period Ts"

    else:

        period = "Wave period T (SPM)"

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    st.header("Results")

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

    st.subheader("Wave height limitations")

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

    # --------------------------------------------------
    # WAVE PERIOD
    # --------------------------------------------------

    st.subheader("Wave period")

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

    # --------------------------------------------------
    # INITIAL WAVE CONDITIONS
    # --------------------------------------------------

    st.subheader("Starting wave conditions")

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

    # --------------------------------------------------
    # WAVE GROWTH GRAPH
    # --------------------------------------------------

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

        "Elapsed time starts at zero and ends "
        "one hour beyond the selected wind duration. "
        "The final curve is the lowest of the fetch, "
        "duration and breaker limits."

    )

    # --------------------------------------------------
    # CSV EXPORT
    # --------------------------------------------------

    st.header("Export results")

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
# NUMERICAL TESTS
# --------------------------------------------------

def self_test():

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # Test against independently evaluated examples.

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

    # Test all model combinations.

    for model in MODELS:

        adjustment_options = (

            [False, True]

            if model == SPM

            else [False]

        )

        for adjusted in adjustment_options:

            duration_options = (

                [False, True]

                if model == SPM

                else [True]

            )

            for native in duration_options:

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

                # Duration inversion.

                for F in (100, 14400, 50000):

                    dur = minimum_duration(

                        model, U, F, 3.5, native

                    )

                    back = equivalent_fetch(

                        model, U, dur, 3.5, native

                    )

                    assert math.isclose(

                        back,

                        F,

                        rel_tol=1e-9

                    )

                # Starting wave height inversion.

                for fraction in (0.01, 0.2, 0.9):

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

                # Test chart consistency.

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

                # Test actual graph rendering.

                fig = make_chart(

                    model,

                    5.333333,

                    3.5,

                    r,

                    native

                )

                fig.canvas.draw()

                plt.close(fig)

                # Test CSV export.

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

                # Invalid starting wave height.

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

    # Test SPM saturation.

    assert math.isinf(

        equivalent_fetch(

            SPM, 9.01, 100, 3.5, True

        )

    )

    # Test zero fetch.

    assert fetch_values(

        YV, 9.01, 0, 3.5

    ) == (0, 0)

    # Independent Young & Verhagen energy and
    # frequency formulation.

    U = 9.01
    F = 14400
    d = 3.5

    X = G * F / U**2
    D = G * d / U**2

    a = math.tanh(0.493 * D**0.75)

    b = math.tanh(0.331 * D**1.01)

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

        YV, U, F, d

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
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    if "--self-test" in sys.argv:

        self_test()

    else:

        main()
