
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import csv
import io
import math

# --------------------------------------------------
# SMB WAVE CALCULATOR
# --------------------------------------------------

G = 9.81

# Fixed significant breaker index
GAMMA_BR = 0.55


# --------------------------------------------------
# SMB FETCH-LIMITED EQUATIONS
# --------------------------------------------------

def hs_fetch(U, F):
    """Fetch-limited significant wave height (m)."""
    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U**2 / G)
        * 0.283
        * np.tanh(0.0125 * X**0.42)
    )


def ts_fetch(U, F):
    """Fetch-limited significant wave period (seconds)."""
    if U <= 0 or F <= 0:
        return 0.0

    X = G * F / U**2

    return (
        (U / G)
        * 7.54
        * np.tanh(0.077 * X**0.25)
    )


# --------------------------------------------------
# SMB MINIMUM DURATION EQUATION
# --------------------------------------------------

def minimum_duration_hours(U, log_X):
    """
    Minimum wind duration in hours.

    log_X = ln(gF/U²)
    """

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

    return (
        0.00183
        * (U / G)
        * math.exp(exponent)
    )


# --------------------------------------------------
# INVERT DURATION EQUATION
# --------------------------------------------------

def equivalent_fetch_from_duration(U, duration_hours):
    """
    Calculates the equivalent dimensionless fetch
    corresponding to the specified wind duration.

    Uses bisection to solve the SMB duration equation.
    """

    if U <= 0 or duration_hours <= 0:
        return 0.0

    low = -50.0
    high = 50.0

    # Check that the solution is bracketed
    if minimum_duration_hours(U, low) > duration_hours:
        return 0.0

    for _ in range(150):
        mid = (low + high) / 2

        calculated_duration = minimum_duration_hours(
            U, mid
        )

        if calculated_duration < duration_hours:
            low = mid
        else:
            high = mid

    log_X = (low + high) / 2

    return math.exp(log_X)


# --------------------------------------------------
# DEPTH-LIMITED WAVE HEIGHT
# --------------------------------------------------

def hs_depth_limited(depth_m):
    """
    Significant breaker index is fixed at 0.55.
    """

    return GAMMA_BR * depth_m


# --------------------------------------------------
# STREAMLIT PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="SMB Wave Height Calculator",
    page_icon="🌊",
    layout="wide"
)

st.title("SMB Wave Height Calculator")

st.write(
    "Calculate significant wave height and wave period "
    "using the SMB fetch-limited, duration-limited and "
    "depth-limited methods."
)

st.info(
    "The significant breaker index is fixed at 0.55."
)


# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

st.sidebar.header("Input parameters")

U = st.sidebar.number_input(
    "Wind speed (m/s)",
    min_value=0.1,
    max_value=100.0,
    value=10.0,
    step=0.5
)

fetch_km = st.sidebar.number_input(
    "Fetch length (km)",
    min_value=0.01,
    max_value=10000.0,
    value=10.0,
    step=1.0
)

duration_hours = st.sidebar.number_input(
    "Wind duration (hours)",
    min_value=0.01,
    max_value=1000.0,
    value=6.0,
    step=0.5
)

depth_m = st.sidebar.number_input(
    "Water depth at breaking location (m)",
    min_value=0.1,
    max_value=1000.0,
    value=5.0,
    step=0.5
)

fetch_m = fetch_km * 1000.0


# --------------------------------------------------
# FETCH-LIMITED RESULTS
# --------------------------------------------------

hs_f = hs_fetch(U, fetch_m)
ts_f = ts_fetch(U, fetch_m)


# --------------------------------------------------
# DURATION-LIMITED RESULTS
# --------------------------------------------------

dimensionless_fetch_duration = (
    equivalent_fetch_from_duration(
        U, duration_hours
    )
)

fetch_duration_m = (
    dimensionless_fetch_duration
    * U**2 / G
)

hs_d = hs_fetch(U, fetch_duration_m)
ts_d = ts_fetch(U, fetch_duration_m)


# --------------------------------------------------
# DEPTH-LIMITED RESULTS
# --------------------------------------------------

hs_b = hs_depth_limited(depth_m)


# --------------------------------------------------
# FINAL SIGNIFICANT WAVE HEIGHT
# --------------------------------------------------

hs = min(hs_f, hs_d, hs_b)


# --------------------------------------------------
# FINAL SIGNIFICANT WAVE PERIOD
# --------------------------------------------------

# Period is limited by fetch and duration.
# No shallow-water period transformation is applied.

ts = min(ts_f, ts_d)


# --------------------------------------------------
# DETERMINE LIMITING CONDITION
# --------------------------------------------------

if hs_b <= hs_f and hs_b <= hs_d:
    limiting_condition = "Depth-limited"
elif hs_d <= hs_f:
    limiting_condition = "Duration-limited"
else:
    limiting_condition = "Fetch-limited"


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

st.header("Calculation results")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Significant wave height",
        f"{hs:.2f} m"
    )

with col2:
    st.metric(
        "Significant wave period",
        f"{ts:.2f} s"
    )

with col3:
    st.metric(
        "Limiting condition",
        limiting_condition
    )


st.subheader("Wave height limits")

results = {
    "Calculation": [
        "Fetch-limited wave height",
        "Duration-limited wave height",
        "Depth-limited wave height",
        "Final significant wave height"
    ],
    "Significant wave height (m)": [
        round(hs_f, 3),
        round(hs_d, 3),
        round(hs_b, 3),
        round(hs, 3)
    ]
}

st.table(results)


st.subheader("Wave period limits")

period_results = {
    "Calculation": [
        "Fetch-limited wave period",
        "Duration-limited wave period",
        "Final significant wave period"
    ],
    "Wave period (s)": [
        round(ts_f, 3),
        round(ts_d, 3),
        round(ts, 3)
    ]
}

st.table(period_results)


# --------------------------------------------------
# DISPLAY BREAKER INDEX
# --------------------------------------------------

st.subheader("Depth limitation")

st.write(
    f"Fixed significant breaker index: "
    f"**{GAMMA_BR:.2f}**"
)

st.write(
    f"Water depth at breaking location: "
    f"**{depth_m:.2f} m**"
)

st.write(
    f"Depth-limited significant wave height: "
    f"**{GAMMA_BR:.2f} × {depth_m:.2f} "
    f"= {hs_b:.2f} m**"
)


# --------------------------------------------------
# FETCH RANGE FOR CHARTS
# --------------------------------------------------

max_fetch = max(
    fetch_m * 1.5,
    fetch_duration_m * 1.5,
    100.0
)

fetch_values = np.linspace(
    1.0,
    max_fetch,
    250
)


# --------------------------------------------------
# WAVE HEIGHT CHART
# --------------------------------------------------

hs_fetch_curve = np.array([
    hs_fetch(U, F)
    for F in fetch_values
])

hs_duration_curve = np.minimum(
    hs_fetch_curve,
    hs_d
)

hs_final_curve = np.minimum(
    hs_duration_curve,
    hs_b
)

fig1, ax1 = plt.subplots(figsize=(10, 5))

ax1.plot(
    fetch_values / 1000,
    hs_fetch_curve,
    label="Fetch-limited",
    linewidth=2
)

ax1.plot(
    fetch_values / 1000,
    hs_duration_curve,
    label="Fetch and duration-limited",
    linewidth=2
)

ax1.plot(
    fetch_values / 1000,
    hs_final_curve,
    label="Including depth limitation",
    linewidth=2
)

ax1.axhline(
    hs_b,
    linestyle="--",
    label="Depth limit (breaker index 0.55)"
)

ax1.axvline(
    fetch_km,
    linestyle=":",
    label="Selected fetch"
)

ax1.scatter(
    [fetch_km],
    [hs],
    zorder=5
)

ax1.set_xlabel("Fetch (km)")
ax1.set_ylabel("Significant wave height (m)")
ax1.set_title("Significant Wave Height versus Fetch")

ax1.grid(True)
ax1.legend()

st.pyplot(fig1)
plt.close(fig1)


# --------------------------------------------------
# WAVE PERIOD CHART
# --------------------------------------------------

ts_fetch_curve = np.array([
    ts_fetch(U, F)
    for F in fetch_values
])

ts_final_curve = np.minimum(
    ts_fetch_curve,
    ts_d
)

fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.plot(
    fetch_values / 1000,
    ts_fetch_curve,
    label="Fetch-limited period",
    linewidth=2
)

ax2.plot(
    fetch_values / 1000,
    ts_final_curve,
    label="Fetch and duration-limited period",
    linewidth=2
)

ax2.axvline(
    fetch_km,
    linestyle=":",
    label="Selected fetch"
)

ax2.scatter(
    [fetch_km],
    [ts],
    zorder=5
)

ax2.set_xlabel("Fetch (km)")
ax2.set_ylabel("Significant wave period (s)")
ax2.set_title("Significant Wave Period versus Fetch")

ax2.grid(True)
ax2.legend()

st.pyplot(fig2)
plt.close(fig2)


# --------------------------------------------------
# CSV DOWNLOAD
# --------------------------------------------------

csv_buffer = io.StringIO()

writer = csv.writer(csv_buffer)

writer.writerow([
    "Parameter",
    "Value",
    "Unit"
])

writer.writerow(["Wind speed", U, "m/s"])
writer.writerow(["Fetch", fetch_km, "km"])
writer.writerow(["Wind duration", duration_hours, "hours"])
writer.writerow(["Breaking depth", depth_m, "m"])
writer.writerow(["Significant breaker index", GAMMA_BR, "-"])

writer.writerow(["Fetch-limited Hs", hs_f, "m"])
writer.writerow(["Duration-limited Hs", hs_d, "m"])
writer.writerow(["Depth-limited Hs", hs_b, "m"])
writer.writerow(["Final significant Hs", hs, "m"])

writer.writerow(["Fetch-limited Ts", ts_f, "s"])
writer.writerow(["Duration-limited Ts", ts_d, "s"])
writer.writerow(["Final significant Ts", ts, "s"])

writer.writerow([
    "Limiting condition",
    limiting_condition,
    ""
])

st.download_button(
    label="Download results as CSV",
    data=csv_buffer.getvalue(),
    file_name="smb_wave_results.csv",
    mime="text/csv"
)


# --------------------------------------------------
# NOTES AND ASSUMPTIONS
# --------------------------------------------------

with st.expander("Calculation method and assumptions"):

    st.markdown("""
    **Fetch-limited significant wave height**

    \\[
    H_s = 0.283\\frac{U^2}{g}
    \\tanh\\left[0.0125
    \\left(\\frac{gF}{U^2}\\right)^{0.42}\\right]
    \\]

    **Fetch-limited significant wave period**

    \\[
    T_s = 7.54\\frac{U}{g}
    \\tanh\\left[0.077
    \\left(\\frac{gF}{U^2}\\right)^{0.25}\\right]
    \\]

    **Duration limitation**

    The SMB minimum-duration equation is inverted numerically
    to calculate an equivalent fetch for the entered wind duration.

    **Depth limitation**

    \\[
    H_{s,b}=0.55h_b
    \\]

    The significant breaker index is fixed at 0.55.

    **Final wave height**

    \\[
    H_s=\\min(H_{s,f},H_{s,d},H_{s,b})
    \\]

    **Important assumptions**

    - Wind speed is entered in m/s.
    - Fetch is entered in km.
    - Wind duration is entered in hours.
    - Water depth is entered in metres.
    - Water depth is the depth at the breaking location.
    - The depth cap is an empirical approximation for irregular waves.
    - The model does not calculate the breaking location from an offshore
      wave condition or seabed profile.
    - Wave period is not transformed for shallow-water effects.
    """)
