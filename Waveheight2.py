"""
SMB Wave Height Over Time — Manual Input Version (Bretschneider Duration)
Prompts for wind speed (knots, assumed at 10 m), then fetch unit (km or NM),
then fetch value.
Output: chart of significant wave height Hs (m) vs time (hours),
        linear time axis 0-4 hr, duration curve saturates at Bretschneider D_min.
        Fetch-limited Hs shown as horizontal dashed line.
"""

import numpy as np
import matplotlib.pyplot as plt

g = 9.81
NM_TO_KM = 1.852

# ---------- SMB core (wind assumed at 10 m) ----------
def hs_fetch(U_kts, F_km):
    """Fetch-limited significant wave height (m)."""
    U = U_kts * 0.514444
    F = F_km * 1000.0
    return (U**2 / g) * 0.283 * np.tanh(0.0125 * (g * F / U**2) ** 0.42)

def d_min_hours(U_kts, F_km):
    """Bretschneider minimum duration (hr) for fetch-limited conditions."""
    U = U_kts * 0.514444
    F = F_km * 1000.0
    X = np.log(g * F / U**2)
    return 0.00183 * np.exp(
        np.sqrt(0.0161 * X**2 - 0.3692 * X + 2.2024) + 0.8798 * X
    )

def hs_duration(U_kts, F_km, t_hr):
    """Duration-limited Hs, time-scaled to saturate at Bretschneider D_min."""
    U = U_kts * 0.514444
    F = F_km * 1000.0
    t = np.asarray(t_hr) * 3600.0
    Dmin_s = d_min_hours(U_kts, F_km) * 3600.0
    t_safe = np.maximum(t, 1e-6)
    t_tilde = (g * F / U**2) * (t_safe / Dmin_s)
    hs = (U**2 / g) * 0.283 * np.tanh(0.0125 * t_tilde ** 0.42)
    if np.ndim(t_hr) > 0:
        hs = np.where(np.asarray(t_hr) == 0, 0.0, hs)
    return hs

# ---------- manual input ----------
def get_input(prompt, min_val, max_val, default=None):
    default_txt = f" [default {default}]" if default is not None else ""
    while True:
        raw = input(f"{prompt}{default_txt}: ").strip()
        if raw == "" and default is not None:
            return float(default)
        try:
            val = float(raw)
        except ValueError:
            print("  ✗ Not a number. Try again.")
            continue
        if not (min_val <= val <= max_val):
            print(f"  ✗ Must be between {min_val} and {max_val}.")
            continue
        return val

def choose_unit():
    """Prompt for fetch unit first: km or NM."""
    while True:
        print("Fetch unit:")
        print("  1 = km (kilometres)")
        print("  2 = NM (nautical miles)")
        choice = input("Choose 1 or 2 [default 1]: ").strip()
        if choice in ("", "1", "km", "KM"):
            return "km"
        elif choice in ("2", "nm", "NM", "nmi", "NMI"):
            return "NM"
        else:
            print("  ✗ Enter 1 or 2. Try again.")

def get_fetch():
    """Prompt for unit first, then fetch value in that unit. Returns (value, unit, km)."""
    unit = choose_unit()
    if unit == "km":
        val = get_input("Fetch (km)", 0.1, 5000.0, default=50.0)
        return val, "km", val
    else:
        val = get_input("Fetch (NM)", 0.05, 2700.0, default=27.0)
        return val, "NM", val * NM_TO_KM

def main():
    print("=" * 60)
    print("  SMB Wave Height Over Time (Bretschneider Duration)")
    print("=" * 60)
    print("Wind speed is assumed to be at 10 m height (no correction).\n")

    U_kts = get_input("Wind speed (knots, @10 m)", 0.1, 100.0, default=20.0)
    F_val, F_unit, F_km = get_fetch()

    # Linear time axis: 0 to 4 hours
    T_MAX = 4.0
    t_hr = np.linspace(0.0, T_MAX, 800)

    # Wave height over time
    hs_d = hs_duration(U_kts, F_km, t_hr)
    hs_f = hs_fetch(U_kts, F_km)
    hs = np.minimum(hs_d, np.full_like(t_hr, hs_f))

    # Bretschneider transition time
    Dmin = d_min_hours(U_kts, F_km)

    # ---------- chart ----------
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(t_hr, hs, '-', color='tab:blue', lw=3,
            label='Significant wave height $H_s$')

    # Fetch-limited ceiling — horizontal dashed line
    ax.axhline(hs_f, color='tab:green', ls='--', lw=2,
               label=f'Fetch-limited $H_s$ = {hs_f:.2f} m')
    ax.annotate(f'Fetch-limited ceiling\n$H_s$ = {hs_f:.2f} m',
                xy=(T_MAX * 0.98, hs_f),
                xytext=(T_MAX * 0.55, hs_f * 1.12),
                fontsize=9, color='tab:green', ha='right',
                arrowprops=dict(arrowstyle='->', color='tab:green', lw=1))

    if Dmin < T_MAX:
        ax.axvspan(0.0, Dmin, color='tab:orange', alpha=0.10,
                   label='Duration-limited (growing)')
        ax.axvspan(Dmin, T_MAX, color='tab:green', alpha=0.10,
                   label='Fetch-limited (saturated)')
        ax.axvline(Dmin, color='red', ls='--', lw=1.5)
        ax.scatter([Dmin], [hs_f], color='red', zorder=5, s=60)
        ax.annotate(f'$D_{{min}}$ = {Dmin:.1f} hr',
                    xy=(Dmin, hs_f),
                    xytext=(min(Dmin + 0.4, T_MAX * 0.7), hs_f * 0.55),
                    fontsize=9, color='red',
                    arrowprops=dict(arrowstyle='->', color='red', lw=1))
    else:
        ax.axvspan(0.0, T_MAX, color='tab:orange', alpha=0.10,
                   label=f'Duration-limited ($D_{{min}}$ = {Dmin:.1f} hr, '
                         f'still growing at 4 hr)')

    ax.set_title(
        f'SMB Wave Height Over Time\n'
        f'Wind {U_kts:.1f} kt @10m, Fetch {F_val:.1f} {F_unit} '
        f'({F_km:.1f} km)'
    )
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Significant Wave Height $H_s$ (m)')
    ax.set_xlim(0.0, T_MAX)
    ax.set_xticks(np.arange(0, T_MAX + 0.5, 0.5))
    ax.set_ylim(0, max(hs_f * 1.30, 0.5))
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig('wave_height_over_time.png', dpi=150)

    # ---------- summary ----------
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"Wind (10 m)          : {U_kts:.2f} kt")
    print(f"Fetch                : {F_val:.1f} {F_unit}"
          + (f" = {F_km:.2f} km" if F_unit == "NM" else ""))
    print(f"Fetch-limited Hs     : {hs_f:.3f} m  (dashed green line)")
    print(f"Bretschneider D_min  : {Dmin:.2f} hr")
    if Dmin > T_MAX:
        print("  (sea still duration-limited at 4 hr)")
    print(f"Hs @ 0.5 hr          : {float(np.interp(0.5, t_hr, hs)):.3f} m")
    print(f"Hs @ 1.0 hr          : {float(np.interp(1.0, t_hr, hs)):.3f} m")
    print(f"Hs @ 2.0 hr          : {float(np.interp(2.0, t_hr, hs)):.3f} m")
    print(f"Hs @ 3.0 hr          : {float(np.interp(3.0, t_hr, hs)):.3f} m")
    print(f"Hs @ 4.0 hr          : {hs[-1]:.3f} m")
    print(f"Chart saved to       : wave_height_over_time.png")
    print("=" * 60)

    plt.show()

if __name__ == "__main__":
    main()