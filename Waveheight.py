
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io
import math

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
        * np.tanh(0.0125 * X**0.42)
    )


def ts_fetch(U, F):
    """Fetch-limited significant wave period in seconds."""

    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U / G)
        * 7.54
        * np.tanh(0.077 * X**0.25)
    )


# --------------------------------------------------
# SMB DURATION-LIMITED EQUATIONS
# --------------------------------------------------

def minimum_duration_hours(U, log_X):
    """
    Minimum duration in hours for dimensionless fetch.

    log_X = ln(gF/U²)
    """

    if U <= 0:
        return float("inf")

    exponent_term = (
        0.0161 * log_X**2
        - 0.3692 * log_X
        + 2.2024
    )

    if exponent_term < 0:
        return float("inf")

    exponent = (
        math.sqrt(exponent_term)
        + 0.8798 * log_X
    )

    try:
        return (
            0.00183
            * (U / G)
            * math.exp(exponent)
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

    low = -50.0
    high = 50.0

    for _ in range(200):
        mid = (low + high) / 2.0

        duration_at_mid = minimum_duration_hours(
            U,
            mid
        )

        if duration_at_mid < duration_hours:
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
# FINAL WAVE HEIGHT
# --------------------------------------------------

def hs_final_at_duration(
    U,
    fetch_m,
    duration_hours,
    depth_m
):
    """
    Final Hs is the lowest of:
    - fetch-limited Hs
    - duration-limited Hs
    - depth-limited Hs
    """

    hs_f = hs_fetch(U, fetch_m)

    _, hs_d, _ = duration_limited_values(
        U,
        duration_hours
    )

    hs_b = hs_depth_limited(depth_m)

    return min(hs_f, hs_d, hs_b)


# --------------------------------------------------
# STREAMLIT PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="SMB Wave Calculator",
    page_icon="🌊",
    layout="wide"
)

st.title("SMB Wave Height Calculator")

st.write(
    "Calculate fetch-limited, duration-limited "
    "and depth-limited significant wave conditions."
)

st.caption(
    "Depth limitation uses a fixed significant breaker "
    "index of 0.55."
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

        st.markdown("""
        The calculator uses the **Sverdrup–Munk–Bretschneider
        (SMB) method** to estimate significant wave height (Hs)
        and significant wave period (Ts).

        Three limitations are considered:

        1. **Fetch limitation:** wave growth restricted by the
           available distance over which the wind blows.

        2. **Duration limitation:** wave growth restricted by
           the time for which the wind blows.

        3. **Depth limitation:** wave height restricted by the
           water depth at the specified breaking location.

        ### Fetch-limited wave height

        \\[
        H_{s,f}=\\frac{U^2}{g}\\,0.283
        \\tanh\\left[0.0125\\left(\\frac{gF}{U^2}\\right)^{0.42}\\right]
        \\]

        ### Fetch-limited wave period

        \\[
        T_{s,f}=\\frac{U}{g}\\,7.54
        \\tanh\\left[0.077\\left(\\frac{gF}{U^2}\\right)^{0.25}\\right]
        \\]

        ### Duration limitation

        The SMB minimum-duration relationship is inverted
        numerically to determine the equivalent fetch
        corresponding to the entered wind duration.

        This equivalent fetch is used to calculate the
        duration-limited Hs and Ts.

        ### Depth limitation

        A fixed significant breaker index of 0.55 is used:

        \\[
        H_{s,b}=0.55h
        \\]

        ### Final significant wave height

        The final result is the lowest of the three limits:

        \\[
        \\boxed{H_s=\\min(H_{s,f},H_{s,d},H_{s,b})}
        \\]

        ### Final significant wave period

        \\[
        \\boxed{T_s=\\min(T_{s,f},T_{s,d})}
        \\]

        ---

        ### Key assumptions

        - Wind speed and direction are constant.
        - Fetch is represented by an effective straight-line distance.
        - Wind blows continuously over the specified duration.
        - The breaker index is fixed at 0.55.
        - Water depth is represented by the entered breaking depth.
        - No additional shoaling, refraction or diffraction
          calculations are included.
        - Wave period is not separately transformed for
          shallow-water effects.

        ### Engineering limitations

        This is a preliminary wave estimation tool, not a
        complete coastal wave-transformation model.

        For detailed engineering design, consider seabed slope,
        bathymetry, wave transformation, breaking behaviour,
        wind variability and applicable coastal engineering
        guidance.
        """)

        st.caption(
            "All internal calculations use SI units: metres, "
            "seconds and metres per second."
        )


# --------------------------------------------------
# CALCULATIONS
# --------------------------------------------------

if U <= 0 or fetch_m <= 0:

    st.warning(
        "Enter a wind speed and fetch greater than zero."
    )

else:

    # Fetch-limited conditions
    hs_f = hs_fetch(U, fetch_m)
    ts_f = ts_fetch(U, fetch_m)

    # Duration-limited conditions
    fetch_duration_m, hs_d, ts_d = duration_limited_values(
        U,
        duration_hours
    )

    # Depth-limited height
    hs_b = hs_depth_limited(depth_m)

    # Final significant wave height
    hs = min(hs_f, hs_d, hs_b)

    # Final significant wave period
    ts = min(ts_f, ts_d)

    # Identify controlling limitation
    if hs_b <= hs_f and hs_b <= hs_d:
        limiting_condition = "Depth limited"

    elif hs_d <= hs_f:
        limiting_condition = "Duration limited"

    else:
        limiting_condition = "Fetch limited"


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

    st.subheader("Wave height limitations")

    result_data = {
        "Condition": [
            "Fetch limited",
            "Duration limited",
            "Depth limited",
            "Final significant wave height"
        ],

        "Significant wave height (m)": [
            round(hs_f, 3),
            round(hs_d, 3),
            round(hs_b, 3),
            round(hs, 3)
        ]
    }

    st.table(result_data)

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


    # --------------------------------------------------
    # CHART: SIGNIFICANT WAVE HEIGHT VS DURATION
    # --------------------------------------------------

    st.header("Significant wave height versus wind duration")

    # X-axis ends exactly one hour after entered duration
    max_duration = duration_hours + 1.0

    duration_range = np.linspace(
        0.05,
        max_duration,
        400
    )

    # Duration-limited Hs for every duration
    hs_duration_curve = np.array([
        duration_limited_values(U, t)[1]
        for t in duration_range
    ])

    # Fetch limit is constant for selected fetch
    hs_fetch_line = np.full(
        len(duration_range),
        hs_f
    )

    # Depth limit is constant for selected depth
    hs_depth_line = np.full(
        len(duration_range),
        hs_b
    )

    # Final constrained Hs at every duration
    hs_final_curve = np.minimum(
        hs_duration_curve,
        np.minimum(
            hs_fetch_line,
            hs_depth_line
        )
    )

    # Selected-duration marker
    selected_hs = hs_final_at_duration(
        U,
        fetch_m,
        duration_hours,
        depth_m
    )

    # Ensure marker matches headline result
    assert abs(selected_hs - hs) < 1e-9

    # Create chart
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        duration_range,
        hs_duration_curve,
        linestyle="--",
        linewidth=1.5,
        label="Duration-only potential"
    )

    ax.plot(
        duration_range,
        hs_fetch_line,
        linestyle=":",
        linewidth=1.8,
        label="Fetch limit"
    )

    ax.plot(
        duration_range,
        hs_depth_line,
        linestyle="-.",
        linewidth=1.8,
        label="Depth limit"
    )

    ax.plot(
        duration_range,
        hs_final_curve,
        linewidth=3,
        label="Final constrained Hs"
    )

    ax.scatter(
        duration_hours,
        selected_hs,
        s=85,
        zorder=5,
        label="Selected duration: final Hs"
    )

    ax.axvline(
        duration_hours,
        linestyle="--",
        linewidth=1,
        alpha=0.6
    )

    ax.set_xlabel("Wind duration (hours)")
    ax.set_ylabel("Significant wave height Hs (m)")

    ax.set_title(
        "SMB Significant Wave Height versus Wind Duration"
    )

    ax.set_xlim(
        0,
        duration_hours + 1.0
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "The x-axis ends one hour after the entered wind duration. "
        "The final constrained curve is the lowest of the "
        "duration-only, fetch and depth limits."
    )


    # --------------------------------------------------
    # CSV DOWNLOAD
    # --------------------------------------------------

    st.header("Export results")

    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)

    writer.writerow(["Parameter", "Value", "Unit"])

    writer.writerow([
        "Wind speed",
        wind_value,
        wind_unit
    ])

    writer.writerow([
        "Wind speed converted",
        U,
        "m/s"
    ])

    writer.writerow([
        "Fetch",
        fetch_value,
        fetch_unit
    ])

    writer.writerow([
        "Fetch converted",
        fetch_m,
        "m"
    ])

    writer.writerow([
        "Wind duration",
        duration_hours,
        "hours"
    ])

    writer.writerow([
        "Breaking depth",
        depth_m,
        "m"
    ])

    writer.writerow([
        "Breaker index",
        GAMMA_BR,
        "-"
    ])

    writer.writerow([
        "Fetch-limited Hs",
        hs_f,
        "m"
    ])

    writer.writerow([
        "Duration-limited Hs",
        hs_d,
        "m"
    ])

    writer.writerow([
        "Depth-limited Hs",
        hs_b,
        "m"
    ])

    writer.writerow([
        "Final Hs",
        hs,
        "m"
    ])

    writer.writerow([
        "Fetch-limited Ts",
        ts_f,
        "s"
    ])

    writer.writerow([
        "Duration-limited Ts",
        ts_d,
        "s"
    ])

    writer.writerow([
        "Final Ts",
        ts,
        "s"
    ])

    writer.writerow([
        "Equivalent duration fetch",
        fetch_duration_m,
        "m"
    ])

    writer.writerow([
        "Controlling limitation",
        limiting_condition,
        ""
    ])

    st.download_button(
        label="Download results as CSV",
        data=csv_buffer.getvalue(),
        file_name="smb_wave_results.csv",
        mime="text/csv"
    )
