import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SMB WAVE HEIGHT OVER TIME
# Bretschneider minimum duration
# Wind assumed at 10 m
# ============================================================

st.set_page_config(
    page_title="SMB Wave Height Calculator",
    page_icon="🌊",
    layout="wide"
)

g = 9.81
NM_TO_KM = 1.852

# ---------- SMB CORE ----------

def hs_fetch(U_kts, F_km):
    """Fetch-limited significant wave height (m)."""
    U = U_kts * 0.514444
    F = F_km * 1000.0

    return (U**2 / g) * 0.283 * np.tanh(
        0.0125 * (g * F / U**2) ** 0.42
    )


def d_min_hours(U_kts, F_km):
    """Bretschneider minimum duration (hr)."""
    U = U_kts * 0.514444
    F = F_km * 1000.0

    X = np.log(g * F / U**2)

    return 0.00183 * np.exp(
        np.sqrt(
            0.0161 * X**2 - 0.3692 * X + 2.2024
        ) + 0.8798 * X
    )


def hs_duration(U_kts, F_km, t_hr):
    """Duration-limited significant wave height."""
    U = U_kts * 0.514444
    F = F_km * 1000.0

    t = np.asarray(t_hr) * 3600.0
    Dmin_s = d_min_hours(U_kts, F_km) * 3600.0

    t_safe = np.maximum(t, 1e-6)

    t_tilde = (g * F / U**2) * (t_safe / Dmin_s)

    hs = (U**2 / g) * 0.283 * np.tanh(
        0.0125 * t_tilde ** 0.42
    )

    if np.ndim(t_hr) > 0:
        hs = np.where(np.asarray(t_hr) == 0, 0.0, hs)

    return hs


# ============================================================
# STREAMLIT INTERFACE
# ============================================================

st.title("🌊 SMB Wave Height Over Time")

st.subheader("Bretschneider Duration Method")

st.write(
    "Calculate significant wave height as a function of "
    "wind speed, fetch and duration."
)

st.info(
    "Wind speed is assumed to be measured at 10 metres. "
    "No wind-height correction is applied."
)

# ---------- INPUTS ----------

col1, col2 = st.columns(2)

with col1:
    U_kts = st.number_input(
        "Wind speed (knots)",
        min_value=0.1,
        max_value=100.0,
        value=20.0,
        step=1.0
    )

with col2:
    F_unit = st.selectbox(
        "Fetch unit",
        ["km", "NM"]
    )

if F_unit == "km":
    F_val = st.number_input(
        "Fetch (kilometres)",
        min_value=0.1,
        max_value=5000.0,
        value=50.0,
        step=1.0
    )
    F_km = F_val

else:
    F_val = st.number_input(
        "Fetch (nautical miles)",
        min_value=0.05,
        max_value=2700.0,
        value=27.0,
        step=1.0
    )
    F_km = F_val * NM_TO_KM


# ---------- CALCULATIONS ----------

T_MAX = 4.0

t_hr = np.linspace(0.0, T_MAX, 800)

hs_d = hs_duration(U_kts, F_km, t_hr)
hs_f = hs_fetch(U_kts, F_km)

hs = np.minimum(hs_d, np.full_like(t_hr, hs_f))

Dmin = d_min_hours(U_kts, F_km)


# ============================================================
# RESULTS
# ============================================================

st.divider()

st.subheader("Calculation results")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Fetch-limited Hs",
    f"{hs_f:.3f} m"
)

c2.metric(
    "Bretschneider Dmin",
    f"{Dmin:.2f} hr"
)

c3.metric(
    "Hs after 4 hours",
    f"{hs[-1]:.3f} m"
)

if Dmin > T_MAX:
    st.warning(
        "The sea remains duration-limited at the end of "
        "the 4-hour calculation period."
    )
else:
    st.success(
        "Fetch-limited conditions are reached within "
        "the 4-hour calculation period."
    )


# ============================================================
# CHART
# ============================================================

st.subheader("Significant wave height development")

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    t_hr,
    hs,
    '-',
    color='tab:blue',
    lw=3,
    label='Significant wave height $H_s$'
)

# Fetch-limited ceiling

ax.axhline(
    hs_f,
    color='tab:green',
    ls='--',
    lw=2,
    label=f'Fetch-limited $H_s$ = {hs_f:.2f} m'
)

ax.annotate(
    f'Fetch-limited ceiling\n$H_s$ = {hs_f:.2f} m',
    xy=(T_MAX * 0.98, hs_f),
    xytext=(T_MAX * 0.55, hs_f * 1.12),
    fontsize=9,
    color='tab:green',
    ha='right',
    arrowprops=dict(
        arrowstyle='->',
        color='tab:green',
        lw=1
    )
)

# Duration transition

if Dmin < T_MAX:

    ax.axvspan(
        0.0,
        Dmin,
        color='tab:orange',
        alpha=0.10,
        label='Duration-limited (growing)'
    )

    ax.axvspan(
        Dmin,
        T_MAX,
        color='tab:green',
        alpha=0.10,
        label='Fetch-limited (saturated)'
    )

    ax.axvline(
        Dmin,
        color='red',
        ls='--',
        lw=1.5
    )

    ax.scatter(
        [Dmin],
        [hs_f],
        color='red',
        zorder=5,
        s=60
    )

    ax.annotate(
        f'$D_{{min}}$ = {Dmin:.1f} hr',
        xy=(Dmin, hs_f),
        xytext=(
            min(Dmin + 0.4, T_MAX * 0.7),
            hs_f * 0.55
        ),
        fontsize=9,
        color='red',
        arrowprops=dict(
            arrowstyle='->',
            color='red',
            lw=1
        )
    )

else:

    ax.axvspan(
        0.0,
        T_MAX,
        color='tab:orange',
        alpha=0.10,
        label=(
            f'Duration-limited '
            f'($D_{{min}}$ = {Dmin:.1f} hr)'
        )
    )


# Chart formatting

ax.set_title(
    f'SMB Wave Height Over Time\n'
    f'Wind {U_kts:.1f} kt @10m, '
    f'Fetch {F_val:.1f} {F_unit} ({F_km:.1f} km)'
)

ax.set_xlabel('Time (hours)')
ax.set_ylabel('Significant Wave Height $H_s$ (m)')

ax.set_xlim(0.0, T_MAX)

ax.set_xticks(
    np.arange(0, T_MAX + 0.5, 0.5)
)

ax.set_ylim(
    0,
    max(hs_f * 1.30, 0.5)
)

ax.grid(True, alpha=0.3)

ax.legend(
    loc='lower right',
    fontsize=9
)

fig.tight_layout()

# IMPORTANT: Streamlit rendering command

st.pyplot(fig)

plt.close(fig)


# ============================================================
# RESULTS TABLE
# ============================================================

st.divider()

st.subheader("Wave height at selected times")

times = [0.5, 1.0, 2.0, 3.0, 4.0]

results = []

for t in times:
    value = float(np.interp(t, t_hr, hs))

    results.append({
        "Time (hours)": t,
        "Significant wave height (m)": round(value, 3)
    })

st.table(results)


# ============================================================
# INPUT SUMMARY
# ============================================================

with st.expander("Calculation input summary"):

    st.write(f"Wind speed: {U_kts:.2f} knots")

    st.write(f"Fetch: {F_val:.2f} {F_unit}")

    st.write(f"Fetch in kilometres: {F_km:.2f} km")

    st.write(f"Fetch-limited Hs: {hs_f:.3f} m")

    st.write(f"Bretschneider Dmin: {Dmin:.3f} hours")

st.caption(
    "SMB wave growth calculation | "
    "Bretschneider minimum duration | "
    "Wind reference height: 10 m"
)
