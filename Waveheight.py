
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io
import math
import sys
import unittest

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

G = 9.81
KNOT_TO_MS = 0.514444
NM_TO_M = 1852.0
KM_TO_M = 1000.0

GAMMA_BR = 0.55

BEAUFORT_MS = {
    0: 0.0,
    1: 0.9,
    2: 2.45,
    3: 4.4,
    4: 6.7,
    5: 9.35,
    6: 12.3,
    7: 15.5,
    8: 18.95,
    9: 22.6,
    10: 26.45,
    11: 30.55,
    12: 33.5
}

# --------------------------------------------------
# SMB FETCH-LIMITED EQUATIONS
# --------------------------------------------------

def hs_fetch(U, F):
    """Fetch-limited significant wave height in metres."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U**2 / G)
        * 0.283
        * math.tanh(0.0125 * X**0.42)
    )


def ts_fetch(U, F):
    """Fetch-limited significant wave period in seconds."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U / G)
        * 7.54
        * math.tanh(0.077 * X**0.25)
    )


# --------------------------------------------------
# SMB DURATION-LIMITED EQUATIONS
# --------------------------------------------------

def log_minimum_duration_hours(U, log_X):
    """
    Natural logarithm of the SMB minimum-duration
    relationship.
    """

    exponent_term = (
        0.0161 * log_X**2
        - 0.3692 * log_X
        + 2.2024
    )

    return (
        math.log(0.00183)
        + math.log(U)
        - math.log(G)
        + math.sqrt(exponent_term)
        + 0.8798 * log_X
    )


def minimum_duration_hours(U, log_X):
    """
    Minimum duration in hours for dimensionless fetch.

    log_X = ln(gF/U²)
    """

    if U <= 0:
        return float("inf")

    try:
        return math.exp(
            log_minimum_duration_hours(U, log_X)
        )

    except OverflowError:
        return float("inf")


def equivalent_fetch_from_duration(U, duration_hours):
    """
    Invert the SMB duration relationship to calculate
    equivalent dimensionless fetch.
    """

    if U <= 0 or duration_hours <= 0:
        return 0.0

    if not math.isfinite(U):
        raise ValueError("Wind speed must be finite.")

    if not math.isfinite(duration_hours):
        raise ValueError("Wind duration must be finite.")

    target = math.log(duration_hours)

    low = -50.0
    high = 50.0

    # Extend search interval if necessary.

    while log_minimum_duration_hours(U, low) > target:
        low *= 2.0

    while log_minimum_duration_hours(U, high) < target:
        high *= 2.0

    # Numerical inversion using bisection.

    for _ in range(100):

        mid = (low + high) / 2.0

        log_duration_at_mid = (
            log_minimum_duration_hours(U, mid)
        )

        if log_duration_at_mid < target:
            low = mid
        else:
            high = mid

    log_X = (low + high) / 2.0

    return math.exp(log_X)


def duration_limited_values(U, duration_hours):
    """
    Calculate equivalent fetch, duration-limited Hs
    and duration-limited Ts.
    """

    if U <= 0 or duration_hours <= 0:
        return 0.0, 0.0, 0.0

    dimensionless_fetch = equivalent_fetch_from_duration(
        U,
        duration_hours
    )

    equivalent_fetch_m = (
        dimensionless_fetch * U**2 / G
    )

    hs = hs_fetch(U, equivalent_fetch_m)
    ts = ts_fetch(U, equivalent_fetch_m)

    return equivalent_fetch_m, hs, ts


# --------------------------------------------------
# DEPTH LIMIT
# --------------------------------------------------

def hs_depth_limited(depth_m):
    """Depth-limited significant wave height."""

    return GAMMA_BR * max(depth_m, 0.0)


# --------------------------------------------------
# STARTING WAVE HEIGHT
# --------------------------------------------------

def initial_duration_from_hs(U, starting_hs):
    """
    Calculate the equivalent initial wind duration
    corresponding to an existing significant wave height.

    The starting wave height is assumed to belong to
    the same SMB wave growth curve as the specified wind.

    The SMB fetch-limited wave height equation is
    inverted analytically.
    """

    if not math.isfinite(starting_hs):
        raise ValueError(
            "Starting wave height must be finite."
        )

    if starting_hs < 0:
        raise ValueError(
            "Starting wave height cannot be negative."
        )

    if starting_hs == 0:
        return 0.0

    if U <= 0 or not math.isfinite(U):

        raise ValueError(
            "Wind speed must be positive for a "
            "nonzero starting wave height."
        )

    # Fully developed SMB significant wave height.

    hs_max = (
        0.283 * U**2 / G
    )

    if starting_hs >= hs_max:

        raise ValueError(
            f"Starting wave height must be below "
            f"the fully developed SMB wave height "
            f"of {hs_max:.3f} m for this wind speed."
        )

    ratio = starting_hs / hs_max

    # Analytical inversion:
    #
    # Hs / Hs_max = tanh(0.0125 * X**0.42)
    #
    # X = (atanh(Hs / Hs_max) / 0.0125)**(1/0.42)
    #
    # Calculate directly in logarithmic form.

    log_X = (
        math.log(
            math.atanh(ratio) / 0.0125
        )
        / 0.42
    )

    initial_duration = minimum_duration_hours(
        U,
        log_X
    )

    return initial_duration


# --------------------------------------------------
# FINAL WAVE HEIGHT
# --------------------------------------------------

def hs_final_at_duration(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    initial_duration=0.0
):
    """
    Final Hs is the lowest of:

    - Fetch-limited Hs
    - Duration-limited Hs
    - Depth-limited Hs

    Duration limitation includes any equivalent
    initial wind duration.
    """

    effective_duration = (
        initial_duration + duration_hours
    )

    hs_f = hs_fetch(U, fetch_m)

    _, hs_d, _ = duration_limited_values(
        U,
        effective_duration
    )

    hs_b = hs_depth_limited(depth_m)

    return min(hs_f, hs_d, hs_b)


# --------------------------------------------------
# WAVE CALCULATIONS
# --------------------------------------------------

def calculate_wave_conditions(
    U,
    fetch_m,
    duration_hours,
    depth_m,
    starting_hs=0.0
):

    inputs = [
        U,
        fetch_m,
        duration_hours,
        depth_m,
        starting_hs
    ]

    if not all(math.isfinite(x) for x in inputs):
        raise ValueError("All inputs must be finite.")

    if U <= 0 or fetch_m <= 0:

        raise ValueError(
            "Enter a wind speed and fetch greater than zero."
        )

    if duration_hours < 0:

        raise ValueError(
            "Wind duration cannot be negative."
        )

    if depth_m <= 0:

        raise ValueError(
            "Water depth must be greater than zero."
        )

    if starting_hs < 0:

        raise ValueError(
            "Starting wave height cannot be negative."
        )

    # Fetch-limited conditions.

    hs_f = hs_fetch(U, fetch_m)
    ts_f = ts_fetch(U, fetch_m)

    # Depth-limited conditions.

    hs_b = hs_depth_limited(depth_m)

    # Maximum wave height permitted by fetch and depth.

    hs_limit = min(hs_f, hs_b)

    # Validate starting wave height.

    if starting_hs > hs_limit:

        raise ValueError(
            f"The starting wave height of "
            f"{starting_hs:.3f} m exceeds the selected "
            f"fetch or depth limit of {hs_limit:.3f} m. "
            "Reduce the starting wave height or revise "
            "the input conditions."
        )

    # Calculate equivalent initial wind duration.

    initial_duration = initial_duration_from_hs(
        U,
        starting_hs
    )

    # Effective duration includes existing wave growth.

    effective_duration = (
        initial_duration + duration_hours
    )

    # Duration-limited conditions.

    fetch_duration_m, hs_d, ts_d = (
        duration_limited_values(
            U,
            effective_duration
        )
    )

    # Final significant wave height.

    hs = min(hs_f, hs_d, hs_b)

    # Final significant wave period.

    ts = min(ts_f, ts_d)

    # Identify controlling limitation.

    if hs_b <= hs_f and hs_b <= hs_d:

        limiting_condition = "Depth limited"

    elif hs_d <= hs_f:

        limiting_condition = "Duration limited"

    else:

        limiting_condition = "Fetch limited"

    return {
        "hs_f": hs_f,
        "ts_f": ts_f,
        "hs_d": hs_d,
        "ts_d": ts_d,
        "hs_b": hs_b,
        "hs": hs,
        "ts": ts,
        "starting_hs": starting_hs,
        "initial_duration": initial_duration,
        "effective_duration": effective_duration,
        "fetch_duration_m": fetch_duration_m,
        "limiting_condition": limiting_condition
    }


# --------------------------------------------------
# WAVE HEIGHT CURVES
# --------------------------------------------------

def calculate_wave_curves(
    U,
    duration_hours,
    results
):
    """
    Calculate chart data using elapsed wind duration.

    The duration axis starts at zero and ends exactly
    one hour after the entered wind duration.
    """

    max_duration = duration_hours + 1.0

    # Include the exact selected duration in the curve.

    duration_range = np.unique(
        np.append(
            np.linspace(
                0.0,
                max_duration,
                400
            ),
            duration_hours
        )
    )

    initial_duration = results["initial_duration"]

    # Duration-limited Hs.

    hs_duration_curve = np.array([

        duration_limited_values(
            U,
            t + initial_duration
        )[1]

        for t in duration_range
    ])

    # Fetch limit is constant for selected fetch.

    hs_fetch_line = np.full(
        len(duration_range),
        results["hs_f"]
    )

    # Depth limit is constant for selected depth.

    hs_depth_line = np.full(
        len(duration_range),
        results["hs_b"]
    )

    # Final constrained wave height.

    hs_final_curve = np.minimum(
        hs_duration_curve,
        np.minimum(
            hs_fetch_line,
            hs_depth_line
        )
    )

    return (
        duration_range,
        hs_duration_curve,
        hs_fetch_line,
        hs_depth_line,
        hs_final_curve
    )


# --------------------------------------------------
# CSV EXPORT FUNCTION
# --------------------------------------------------

def create_csv(
    wind_value,
    wind_unit,
    U,
    fetch_value,
    fetch_unit,
    fetch_m,
    duration_hours,
    depth_m,
    use_starting_hs,
    results
):

    csv_buffer = io.StringIO()

    writer = csv.writer(csv_buffer)

    writer.writerow([
        "Parameter",
        "Value",
        "Unit"
    ])

    rows = [

        [
            "Wind speed",
            wind_value,
            wind_unit
        ],

        [
            "Wind speed converted",
            U,
            "m/s"
        ],

        [
            "Fetch",
            fetch_value,
            fetch_unit
        ],

        [
            "Fetch converted",
            fetch_m,
            "m"
        ],

        [
            "Wind duration",
            duration_hours,
            "hours"
        ],

        [
            "Breaking depth",
            depth_m,
            "m"
        ],

        [
            "Breaker index",
            GAMMA_BR,
            "-"
        ],

        [
            "Starting wave height enabled",
            use_starting_hs,
            ""
        ],

        [
            "Starting Hs",
            results["starting_hs"],
            "m"
        ],

        [
            "Equivalent initial duration",
            results["initial_duration"],
            "hours"
        ],

        [
            "Effective wind duration",
            results["effective_duration"],
            "hours"
        ],

        [
            "Fetch-limited Hs",
            results["hs_f"],
            "m"
        ],

        [
            "Duration-limited Hs",
            results["hs_d"],
            "m"
        ],

        [
            "Depth-limited Hs",
            results["hs_b"],
            "m"
        ],

        [
            "Final Hs",
            results["hs"],
            "m"
        ],

        [
            "Fetch-limited Ts",
            results["ts_f"],
            "s"
        ],

        [
            "Duration-limited Ts",
            results["ts_d"],
            "s"
        ],

        [
            "Final Ts",
            results["ts"],
            "s"
        ],

        [
            "Equivalent duration fetch",
            results["fetch_duration_m"],
            "m"
        ],

        [
            "Controlling limitation",
            results["limiting_condition"],
            ""
        ]

    ]

    writer.writerows(rows)

    return csv_buffer.getvalue()


# --------------------------------------------------
# STREAMLIT PAGE
# --------------------------------------------------

def main():

    st.set_page_config(
        page_title="SMB Wave Calculator",
        page_icon="🌊",
        layout="wide"
    )

    st.title("SMB Wave Height Calculator")

    st.write(
        "Calculate fetch-limited, duration-limited "
        "and depth-limited significant wave conditions, "
        "including an optional starting wave height."
    )

    st.caption(
        "Depth limitation uses a fixed significant "
        "breaker index of 0.55."
    )

    # --------------------------------------------------
    # INPUTS
    # --------------------------------------------------

    st.header("Input conditions")

    col1, col2 = st.columns(2)

    with col1:

        wind_unit = st.selectbox(
            "Wind speed units",
            ["knots", "Beaufort", "m/s"],
            index=0
        )

        if wind_unit == "knots":

            wind_value = st.number_input(
                "Wind speed (knots)",
                min_value=0.0,
                value=10.0,
                step=1.0
            )

            U = wind_value * KNOT_TO_MS

        elif wind_unit == "Beaufort":

            beaufort_value = st.selectbox(
                "Beaufort force",
                list(range(13)),
                index=6
            )

            U = BEAUFORT_MS[beaufort_value]

            wind_value = beaufort_value

            st.caption(
                f"Representative wind speed: {U:.2f} m/s"
            )

        else:

            wind_value = st.number_input(
                "Wind speed (m/s)",
                min_value=0.0,
                value=10.0,
                step=0.5
            )

            U = wind_value

    with col2:

        fetch_unit = st.selectbox(
            "Fetch units",
            ["nautical miles", "km"],
            index=0
        )

        if fetch_unit == "nautical miles":

            fetch_value = st.number_input(
                "Fetch (nautical miles)",
                min_value=0.0,
                value=10.0,
                step=1.0
            )

            fetch_m = fetch_value * NM_TO_M

        else:

            fetch_value = st.number_input(
                "Fetch (km)",
                min_value=0.0,
                value=10.0,
                step=1.0
            )

            fetch_m = fetch_value * KM_TO_M

    col3, col4 = st.columns(2)

    with col3:

        duration_hours = st.number_input(
            "Wind duration (hours)",
            min_value=0.01,
            value=4.0,
            step=1.0
        )

    with col4:

        depth_m = st.number_input(
            "Water depth at breaking location (m)",
            min_value=0.01,
            value=3.0,
            step=0.5
        )

    # --------------------------------------------------
    # OPTIONAL STARTING WAVE HEIGHT
    # --------------------------------------------------

    st.subheader("Initial wave conditions")

    use_starting_hs = st.checkbox(
        "Include starting wave height",
        value=False
    )

    starting_hs = 0.0

    if use_starting_hs:

        starting_hs = st.number_input(
            "Starting significant wave height Hs₀ (m)",
            min_value=0.0,
            value=0.1,
            step=0.1,
            format="%.3f",
            help=(
                "Significant wave height already present "
                "at the start of the specified wind duration."
            )
        )

        st.caption(
            "Existing waves are assumed to be compatible "
            "with the specified wind speed and direction."
        )

        if U > 0 and fetch_m > 0:

            hs_allowed = min(
                hs_fetch(U, fetch_m),
                hs_depth_limited(depth_m)
            )

            st.caption(
                f"Maximum height permitted by the "
                f"selected fetch and depth: "
                f"{hs_allowed:.3f} m."
            )

    # --------------------------------------------------
    # METHODOLOGY INFORMATION BUTTON
    # --------------------------------------------------

    if "show_methodology" not in st.session_state:

        st.session_state.show_methodology = False

    if st.button("ℹ️ Methodology & assumptions"):

        st.session_state.show_methodology = (
            not st.session_state.show_methodology
        )

    if st.session_state.show_methodology:

        with st.container(border=True):

            st.subheader("Calculation methodology")

            st.markdown(r"""
The calculator uses the **Sverdrup–Munk–Bretschneider
(SMB) method** to estimate significant wave height (Hs)
and significant wave period (Ts).

Three limitations are considered:

1. **Fetch limitation:** wave growth restricted by the
   available distance over which the wind blows.

2. **Duration limitation:** wave growth restricted by the
   time for which the wind blows, including equivalent
   initial wind duration where applicable.

3. **Depth limitation:** wave height restricted by the
   water depth at the specified breaking location.

### Fetch-limited wave height

$$
H_{s,f}=\frac{U^2}{g}\,0.283
\tanh\left[
0.0125\left(\frac{gF}{U^2}\right)^{0.42}
\right]
$$

### Fetch-limited wave period

$$
T_{s,f}=\frac{U}{g}\,7.54
\tanh\left[
0.077\left(\frac{gF}{U^2}\right)^{0.25}
\right]
$$

### Duration limitation

The dimensionless fetch is defined as:

$$
X=\frac{gF}{U^2}
$$

The minimum-duration relationship is:

$$
t_{\min} =
0.00183\frac{U}{g}
\exp\left[
\sqrt{
0.0161(\ln X)^2
-0.3692\ln X
+2.2024
}
+0.8798\ln X
\right]
$$

The SMB minimum-duration relationship is inverted
numerically to determine the equivalent fetch
corresponding to the effective wind duration.

This equivalent fetch is used to calculate the
duration-limited Hs and Ts.

---

### Starting significant wave height

When an initial significant wave height is specified,
the calculator estimates the equivalent wind duration
required to generate that wave height along the same
SMB wave growth curve.

The fully developed SMB significant wave height is:

$$
H_{s,\infty}=0.283\frac{U^2}{g}
$$

The starting wave height is converted into an
equivalent dimensionless fetch:

$$
X_0=
\left[
\frac{
\operatorname{atanh}
\left(
\frac{H_{s,0}}{H_{s,\infty}}
\right)
}{0.0125}
\right]^{1/0.42}
$$

The equivalent initial wind duration is calculated
from the SMB minimum-duration relationship:

$$
t_0=t_{\min}(X_0)
$$

The effective wind duration is:

$$
\boxed{
t_{\mathrm{eff}}=t_0+t_{\mathrm{wind}}
}
$$

The starting wave height is therefore incorporated as
an initial condition in the nonlinear SMB wave growth
relationship rather than being added directly to the
newly generated wave height.

If the starting wave height option is disabled or
the starting wave height is zero, the original
SMB calculation is recovered.

Starting wave heights above the fetch or depth limit,
or at or above the fully developed wave height, are
rejected.

### Depth limitation

A fixed significant breaker index of 0.55 is used:

$$
H_{s,b}=0.55h
$$

### Final significant wave height

The final result is the lowest of the three limits:

$$
\boxed{
H_s=
\min
\left(
H_{s,f},
H_{s,d}(t_{\mathrm{eff}}),
H_{s,b}
\right)
}
$$

### Final significant wave period

$$
\boxed{
T_s=
\min
\left(
T_{s,f},
T_{s,d}(t_{\mathrm{eff}})
\right)
}
$$

---

### Key assumptions

- Wind speed and direction are constant.
- Fetch is represented by an effective straight-line distance.
- Wind blows continuously over the specified duration.
- Existing waves are compatible with the specified wind.
- The initial wave period is inferred from the SMB growth
  relationship rather than specified independently.
- The breaker index is fixed at 0.55.
- Water depth is represented by the entered breaking depth.
- No additional shoaling, refraction or diffraction
  calculations are included.
- Wave period is not separately transformed for
  shallow-water effects.
- Independent incoming swell and wave decay are not modelled.

### Engineering limitations

This is a preliminary wave estimation tool, not a
complete coastal wave-transformation model.

The equivalent initial-duration approach is a modelling
assumption for existing wind-generated waves. It is not
a separately validated swell or wave-decay model.

For detailed engineering design, consider seabed slope,
bathymetry, wave transformation, breaking behaviour,
wind variability and applicable coastal engineering
guidance.
""")

            st.caption(
                "Internal calculations use metres, seconds "
                "and metres per second. Wind duration in the "
                "duration relationship is expressed in hours."
            )

    # --------------------------------------------------
    # VALIDATE INPUTS
    # --------------------------------------------------

    if U <= 0 or fetch_m <= 0:

        st.warning(
            "Enter a wind speed and fetch greater than zero."
        )

        return

    # --------------------------------------------------
    # CALCULATIONS
    # --------------------------------------------------

    try:

        results = calculate_wave_conditions(
            U,
            fetch_m,
            duration_hours,
            depth_m,
            starting_hs
        )

    except (ValueError, OverflowError) as error:

        st.error(str(error))

        return

    hs_f = results["hs_f"]
    ts_f = results["ts_f"]

    hs_d = results["hs_d"]
    ts_d = results["ts_d"]

    hs_b = results["hs_b"]

    hs = results["hs"]
    ts = results["ts"]

    initial_duration = results["initial_duration"]
    effective_duration = results["effective_duration"]

    fetch_duration_m = results["fetch_duration_m"]

    limiting_condition = results["limiting_condition"]

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    st.header("Results")

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Final significant wave height",
        f"{hs:.2f} m"
    )

    r2.metric(
        "Final significant wave period",
        f"{ts:.2f} s"
    )

    r3.metric(
        "Controlling limitation",
        limiting_condition
    )

    # --------------------------------------------------
    # INITIAL WAVE GROWTH SUMMARY
    # --------------------------------------------------

    st.subheader("Initial wave growth conditions")

    i1, i2, i3, i4 = st.columns(4)

    i1.metric(
        "Starting wave height",
        f"{starting_hs:.2f} m"
    )

    i2.metric(
        "Equivalent initial duration",
        f"{initial_duration:.2f} h"
    )

    i3.metric(
        "Actual wind duration",
        f"{duration_hours:.2f} h"
    )

    i4.metric(
        "Effective wind duration",
        f"{effective_duration:.2f} h"
    )

    if starting_hs > 0:

        st.caption(
            "Effective wind duration is the sum of "
            "the equivalent initial duration and "
            "the entered wind duration."
        )

    else:

        st.caption(
            "No initial wave growth is included."
        )

    # --------------------------------------------------
    # WAVE HEIGHT LIMITATIONS
    # --------------------------------------------------

    st.subheader("Wave height limitations")

    result_data = {

        "Condition": [

            "Starting significant wave height",
            "Fetch limited",
            "Duration limited",
            "Depth limited",
            "Final significant wave height"

        ],

        "Significant wave height (m)": [

            round(starting_hs, 3),
            round(hs_f, 3),
            round(hs_d, 3),
            round(hs_b, 3),
            round(hs, 3)

        ]
    }

    st.table(result_data)

    # --------------------------------------------------
    # WAVE PERIOD
    # --------------------------------------------------

    st.subheader("Wave period")

    st.write(
        f"Fetch-limited period: **{ts_f:.2f} s**"
    )

    st.write(
        f"Duration-limited period: **{ts_d:.2f} s**"
    )

    st.write(
        f"Final significant wave period: **{ts:.2f} s**"
    )

    st.write(
        f"Equivalent duration fetch: "
        f"**{fetch_duration_m / 1000:.2f} km**"
    )

    if starting_hs > 0:

        _, _, starting_ts = duration_limited_values(
            U,
            initial_duration
        )

        st.write(
            f"Inferred starting significant wave period: "
            f"**{starting_ts:.2f} s**"
        )

    # --------------------------------------------------
    # CHART: SIGNIFICANT WAVE HEIGHT VS WIND DURATION
    # --------------------------------------------------

    st.header(
        "Significant wave height versus wind duration"
    )

    (
        duration_range,
        hs_duration_curve,
        hs_fetch_line,
        hs_depth_line,
        hs_final_curve

    ) = calculate_wave_curves(
        U,
        duration_hours,
        results
    )

    # Selected-duration marker.

    selected_hs = hs_final_at_duration(
        U,
        fetch_m,
        duration_hours,
        depth_m,
        initial_duration
    )

    # Ensure marker matches headline result.

    if not math.isclose(
        selected_hs,
        hs,
        rel_tol=1e-10,
        abs_tol=1e-12
    ):

        st.error(
            "The chart marker does not match the final result."
        )

        return

    # Create chart.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    # Duration-only potential.

    ax.plot(
        duration_range,
        hs_duration_curve,
        color="tab:blue",
        linestyle="--",
        linewidth=1.5,
        label="Duration-only potential"
    )

    # Fetch limit.

    ax.plot(
        duration_range,
        hs_fetch_line,
        color="tab:orange",
        linestyle=":",
        linewidth=1.8,
        label="Fetch limit"
    )

    # Depth limit.

    ax.plot(
        duration_range,
        hs_depth_line,
        color="tab:green",
        linestyle="-.",
        linewidth=1.8,
        label="Depth limit"
    )

    # Final constrained significant wave height.

    ax.plot(
        duration_range,
        hs_final_curve,
        color="navy",
        linewidth=3,
        label="Final constrained Hs"
    )

    # Optional comparison curve with no starting waves.

    if starting_hs > 0:

        hs_zero_start_curve = np.array([

            hs_final_at_duration(
                U,
                fetch_m,
                t,
                depth_m,
                0.0
            )

            for t in duration_range
        ])

        ax.plot(
            duration_range,
            hs_zero_start_curve,
            color="grey",
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
            label="Final Hs without starting waves"
        )

        # Starting wave height marker.

        ax.scatter(
            0.0,
            starting_hs,
            s=85,
            color="purple",
            marker="D",
            zorder=6,
            clip_on=False,
            label="Starting Hs"
        )

    # Selected-duration marker.

    ax.scatter(
        duration_hours,
        selected_hs,
        s=100,
        color="red",
        zorder=7,
        label="Selected duration: final Hs"
    )

    # Selected-duration vertical line.

    ax.axvline(
        duration_hours,
        color="grey",
        linestyle="--",
        linewidth=1,
        alpha=0.6
    )

    # Marker annotation.

    ax.annotate(

        f"Hs = {selected_hs:.2f} m\n"
        f"t = {duration_hours:.2f} h",

        xy=(
            duration_hours,
            selected_hs
        ),

        xytext=(-12, 12),

        textcoords="offset points",

        horizontalalignment="right",

        fontsize=9
    )

    ax.set_xlabel(
        "Elapsed wind duration (hours)"
    )

    ax.set_ylabel(
        "Significant wave height Hs (m)"
    )

    ax.set_title(
        "SMB Significant Wave Height versus Wind Duration"
    )

    # X-axis ends exactly one hour after entered duration.

    ax.set_xlim(
        0,
        duration_hours + 1.0
    )

    ax.set_ylim(
        bottom=0
    )

    ax.grid(
        True,
        alpha=0.3
    )

    ax.legend(
        loc="best"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The x-axis represents actual elapsed wind duration "
        "and ends one hour after the entered duration. "
        "The final constrained curve is the lowest of the "
        "duration-only, fetch and depth limits."
    )

    if starting_hs > 0:

        st.caption(
            "The navy curve starts at the entered significant "
            "wave height. The grey dashed curve shows the "
            "corresponding result without existing waves."
        )

    # --------------------------------------------------
    # CSV DOWNLOAD
    # --------------------------------------------------

    st.header("Export results")

    csv_data = create_csv(
        wind_value,
        wind_unit,
        U,
        fetch_value,
        fetch_unit,
        fetch_m,
        duration_hours,
        depth_m,
        use_starting_hs,
        results
    )

    st.download_button(

        label="Download results as CSV",

        data=csv_data,

        file_name="smb_wave_results.csv",

        mime="text/csv"

    )


# --------------------------------------------------
# NUMERICAL TESTS
# --------------------------------------------------

class TestSMBCalculator(unittest.TestCase):

    def test_zero_starting_wave_height(self):

        U = 12.0
        F = 50000.0
        duration = 4.0
        depth = 10.0

        results = calculate_wave_conditions(
            U,
            F,
            duration,
            depth,
            0.0
        )

        _, hs_d, ts_d = duration_limited_values(
            U,
            duration
        )

        expected_hs = min(
            hs_fetch(U, F),
            hs_d,
            hs_depth_limited(depth)
        )

        expected_ts = min(
            ts_fetch(U, F),
            ts_d
        )

        self.assertAlmostEqual(
            results["hs"],
            expected_hs,
            places=10
        )

        self.assertAlmostEqual(
            results["ts"],
            expected_ts,
            places=10
        )


    def test_starting_height_inversion(self):

        for U in [5.0, 10.0, 15.0, 25.0]:

            hs_max = 0.283 * U**2 / G

            for fraction in [0.01, 0.1, 0.5, 0.9]:

                starting_hs = hs_max * fraction

                initial_duration = (
                    initial_duration_from_hs(
                        U,
                        starting_hs
                    )
                )

                _, recovered_hs, _ = (
                    duration_limited_values(
                        U,
                        initial_duration
                    )
                )

                self.assertAlmostEqual(
                    recovered_hs,
                    starting_hs,
                    places=9
                )


    def test_duration_inversion(self):

        for U in [5.0, 10.0, 20.0]:

            for X in [1.0, 100.0, 10000.0]:

                duration = minimum_duration_hours(
                    U,
                    math.log(X)
                )

                recovered_X = equivalent_fetch_from_duration(
                    U,
                    duration
                )

                self.assertTrue(
                    math.isclose(
                        X,
                        recovered_X,
                        rel_tol=1e-10
                    )
                )


    def test_starting_height_at_zero_duration(self):

        results = calculate_wave_conditions(
            12.0,
            100000.0,
            0.0,
            30.0,
            0.3
        )

        self.assertAlmostEqual(
            results["hs"],
            0.3,
            places=9
        )


    def test_fetch_limitation(self):

        results = calculate_wave_conditions(
            12.0,
            1000.0,
            24.0,
            30.0,
            0.01
        )

        self.assertEqual(
            results["limiting_condition"],
            "Fetch limited"
        )


    def test_depth_limitation(self):

        results = calculate_wave_conditions(
            12.0,
            100000.0,
            24.0,
            0.1,
            0.01
        )

        self.assertEqual(
            results["limiting_condition"],
            "Depth limited"
        )


    def test_invalid_starting_height(self):

        with self.assertRaises(ValueError):

            calculate_wave_conditions(
                12.0,
                1000.0,
                4.0,
                0.1,
                2.0
            )


    def test_invalid_wind_speed(self):

        with self.assertRaises(ValueError):

            calculate_wave_conditions(
                0.0,
                1000.0,
                4.0,
                3.0
            )


    def test_chart_consistency(self):

        U = 12.0
        F = 100000.0
        duration = 4.0
        depth = 10.0
        start = 0.3

        results = calculate_wave_conditions(
            U,
            F,
            duration,
            depth,
            start
        )

        t, hd, hf, hb, H = calculate_wave_curves(
            U,
            duration,
            results
        )

        self.assertEqual(t[0], 0.0)

        self.assertEqual(
            t[-1],
            duration + 1.0
        )

        self.assertAlmostEqual(
            H[0],
            start,
            places=9
        )

        selected_index = np.where(
            t == duration
        )[0][0]

        self.assertAlmostEqual(
            H[selected_index],
            results["hs"],
            places=9
        )

        self.assertTrue(
            np.all(H <= hf)
        )

        self.assertTrue(
            np.all(H <= hb)
        )


    def test_csv_export(self):

        U = 12.0
        F = 100000.0

        results = calculate_wave_conditions(
            U,
            F,
            4.0,
            10.0,
            0.3
        )

        csv_data = create_csv(
            12.0,
            "m/s",
            U,
            100.0,
            "km",
            F,
            4.0,
            10.0,
            True,
            results
        )

        rows = {

            row["Parameter"]: row

            for row in csv.DictReader(
                io.StringIO(csv_data)
            )
        }

        self.assertAlmostEqual(

            float(
                rows["Starting Hs"]["Value"]
            ),

            0.3
        )

        self.assertAlmostEqual(

            float(
                rows["Final Hs"]["Value"]
            ),

            results["hs"]
        )


# --------------------------------------------------
# START APPLICATION OR RUN TESTS
# --------------------------------------------------

if __name__ == "__main__":

    if "--self-test" in sys.argv:

        unittest.main(
            argv=[sys.argv[0]],
            verbosity=2
        )

    else:

        main()

