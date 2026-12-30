import os
import re
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")  # Must be set before importing pyplot for multiprocessing

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# GENERAL CONFIGURATION
# ============================================================
DATA_DIR = "resultados_QFT"
PLOT_DIR = "graficas_Veff"
MAX_WORKERS = os.cpu_count() or 4

# Focus window in phi so the quartic term does not flatten differences near the origin
PHI_MAX_MAIN = 2.0        # Upper limit for the main panel
PHI_MAX_INSET = 1.2       # Zoom inset window near the origin/minimum
MIRROR_Z2 = False         # Set True to mirror [-phi, phi] and display the double well

TEMP_ORDER = ["T0.7Tc", "Tc", "T1.3Tc", "TcBase"]
TEMP_LABELS = {
    "T0.7Tc": r"$T = 0.7\,T_c(\Omega, R)$",
    "Tc":     r"$T = T_c(\Omega, R)$",
    "T1.3Tc": r"$T = 1.3\,T_c(\Omega, R)$",
    "TcBase": r"$T = T_c(0, R)$ (fixed)",
}

LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]

CSV_PATTERN = re.compile(r"^Veff_O([0-9]+(?:\.[0-9]+)?)_(TcBase|T0\.7Tc|Tc|T1\.3Tc)\.csv$")
FOLDER_PATTERN = re.compile(r"^R([0-9]+(?:\.[0-9]+)?)$")


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "legend.fontsize": 9.5,
        "lines.linewidth": 1.8,
        "figure.dpi": 300,
    })


# ============================================================
# FILE DISCOVERY (R* SUBFOLDERS + LOOSE R=0.00 FILES IN ROOT)
# ============================================================
def discover_veff_files(data_dir):
    """
    Returns a nested dict:
        data[r_label][temp_tag] = [(omega_float, filepath), ...]
    Loose CSVs in `data_dir` are assigned to R = "0.00".
    """
    data = {}

    def scan_directory(directory, r_label):
        for filepath in glob.glob(os.path.join(directory, "Veff_O*.csv")):
            fname = os.path.basename(filepath)
            match = CSV_PATTERN.match(fname)
            if not match:
                continue
            omega_val = float(match.group(1))
            temp_tag = match.group(2)
            data.setdefault(r_label, {}).setdefault(temp_tag, []).append((omega_val, filepath))

    # 1. Loose files in resultados_QFT/ -> R = 0.00
    scan_directory(data_dir, "0.00")

    # 2. Subfolders R0.10, R0.20, R0.25, R0.50, R1.00, R2.00, etc.
    for entry in sorted(os.listdir(data_dir)):
        full_path = os.path.join(data_dir, entry)
        if not os.path.isdir(full_path):
            continue
        match = FOLDER_PATTERN.match(entry)
        if match:
            r_label = f"{float(match.group(1)):.2f}"
            scan_directory(full_path, r_label)

    # Sort each list by ascending Omega
    for r_label in data:
        for temp_tag in data[r_label]:
            data[r_label][temp_tag].sort(key=lambda item: item[0])

    return data


# ============================================================
# DATA LOADING & HELPERS
# ============================================================
def load_normalized_veff(filepath, phi_max=None):
    df = pd.read_csv(filepath).sort_values("phi").reset_index(drop=True)
    phi = df["phi"].to_numpy(dtype=float)
    v_norm = df["Veff"].to_numpy(dtype=float) - float(df["Veff"].iloc[0])

    if phi_max is not None:
        mask = phi <= phi_max
        phi = phi[mask]
        v_norm = v_norm[mask]

    return phi, v_norm


def maybe_mirror(phi, vals):
    if not MIRROR_Z2:
        return phi, vals
    if len(phi) > 0 and np.isclose(phi[0], 0.0):
        return np.concatenate([-phi[:0:-1], phi]), np.concatenate([vals[:0:-1], vals])
    return np.concatenate([-phi[::-1], phi]), np.concatenate([vals[::-1], vals])


# ============================================================
# TASK 1: V_eff + ROTATIONAL DIFFERENCE ΔV_eff(Ω) PER (R, T)
# ============================================================
def task_plot_omega_comparison(args):
    r_label, temp_tag, omega_files, out_dir = args
    configure_style()

    curves = []
    for omega_val, fpath in omega_files:
        phi, v_norm = load_normalized_veff(fpath, phi_max=PHI_MAX_MAIN)
        curves.append((omega_val, phi, v_norm))

    # Reference: lowest available Omega (typically Omega = 0)
    ref_omega, ref_phi, ref_v = curves[0]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(7.5, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.3], "hspace": 0.08}
    )

    colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(curves)))
    ax_inset = ax_top.inset_axes([0.12, 0.48, 0.42, 0.44])

    max_abs_diff = 0.0

    for idx, (omega_val, phi, v_norm) in enumerate(curves):
        color = colors[idx]
        ls = LINESTYLES[idx % len(LINESTYLES)]
        label = rf"$\Omega = {omega_val:.2f}$"

        ref_interp = np.interp(phi, ref_phi, ref_v)
        diff = v_norm - ref_interp
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(diff))))

        phi_p, v_p = maybe_mirror(phi, v_norm)
        phi_d, d_p = maybe_mirror(phi, diff)

        ax_top.plot(phi_p, v_p, color=color, linestyle=ls, label=label)
        ax_bot.plot(phi_d, d_p, color=color, linestyle=ls, label=label)

        mask_in = phi <= PHI_MAX_INSET
        phi_in, v_in = maybe_mirror(phi[mask_in], v_norm[mask_in])
        ax_inset.plot(phi_in, v_in, color=color, linestyle=ls, linewidth=1.4)

    # Top panel styling
    ax_top.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax_top.set_ylabel(r"$\tilde{V}_{\mathrm{eff}}(\phi) = V_{\mathrm{eff}}(\phi) - V_{\mathrm{eff}}(0)$")
    ax_top.set_title(
        rf"Effective Potential | $R = {r_label}$, {TEMP_LABELS.get(temp_tag, temp_tag)}"
    )
    ax_top.grid(alpha=0.35, linestyle="--")
    ax_top.legend(loc="upper right", frameon=True, title=r"Rotation")

    # Inset styling
    ax_inset.axhline(0.0, color="black", linestyle=":", linewidth=0.7, alpha=0.6)
    ax_inset.set_title(rf"Zoom $|\phi| \leq {PHI_MAX_INSET}$", fontsize=8.5)
    ax_inset.tick_params(labelsize=7.5)
    ax_inset.grid(alpha=0.25, linestyle="--")

    # Bottom panel styling (difference relative to reference Omega)
    ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax_bot.set_xlabel(r"$\phi$")
    ax_bot.set_ylabel(
        rf"$\tilde{{V}}_{{\mathrm{{eff}}}}(\Omega) - \tilde{{V}}_{{\mathrm{{eff}}}}({ref_omega:.2f})$"
    )
    ax_bot.grid(alpha=0.35, linestyle="--")
    ax_bot.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    if max_abs_diff < 1e-12:
        ax_bot.text(
            0.5, 0.5, "No detectable numerical difference (< 1e-12)",
            transform=ax_bot.transAxes, ha="center", va="center",
            fontsize=10, color="crimson",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
        )

    out_file = os.path.join(out_dir, f"Veff_R{r_label}_{temp_tag}_vs_Omega.pdf")
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    return f"[OK] R={r_label} | {temp_tag:<6} | max|dV_eff| = {max_abs_diff:.3e} -> {out_file}"


# ============================================================
# TASK 2: THERMAL TRANSITION (BELOW / AT / ABOVE Tc) AT FIXED Ω
# ============================================================
def task_plot_temp_transition_fixed_omega(args):
    r_label, omega_val, temp_map, out_dir = args
    configure_style()

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    palette = {
        "T0.7Tc": ("#1f77b4", "-"),
        "Tc":     ("#d62728", "--"),
        "T1.3Tc": ("#2ca02c", "-."),
        "TcBase": ("#9467bd", ":"),
    }

    for tag in TEMP_ORDER:
        if tag not in temp_map:
            continue
        phi, v_norm = load_normalized_veff(temp_map[tag], phi_max=PHI_MAX_MAIN)
        phi_p, v_p = maybe_mirror(phi, v_norm)
        color, ls = palette.get(tag, ("black", "-"))
        ax.plot(phi_p, v_p, color=color, linestyle=ls, label=TEMP_LABELS.get(tag, tag))

    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$V_{\mathrm{eff}}(\phi) - V_{\mathrm{eff}}(0)$")
    ax.set_title(rf"Thermal Transition at $R = {r_label}$, $\Omega = {omega_val:.2f}$")
    ax.grid(alpha=0.35, linestyle="--")
    ax.legend(loc="best", frameon=True, title=r"Temperature")

    out_file = os.path.join(out_dir, f"Veff_R{r_label}_O{omega_val:.2f}_vs_T.pdf")
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    return f"[OK] R={r_label} | Omega={omega_val:.2f} (T evolution) -> {out_file}"


# ============================================================
# TASK 3: 2x2 SUMMARY GRID PER RADIUS R (ALL TEMP REGIMES)
# ============================================================
def task_plot_summary_grid_for_radius(args):
    r_label, temp_dict, out_dir = args
    configure_style()

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), sharex=True)
    axes = axes.ravel()

    for ax, tag in zip(axes, TEMP_ORDER):
        omega_files = temp_dict.get(tag, [])
        if not omega_files:
            ax.set_visible(False)
            continue

        colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(omega_files)))
        for idx, (omega_val, fpath) in enumerate(omega_files):
            phi, v_norm = load_normalized_veff(fpath, phi_max=PHI_MAX_INSET)
            phi_p, v_p = maybe_mirror(phi, v_norm)
            ax.plot(
                phi_p, v_p,
                color=colors[idx],
                linestyle=LINESTYLES[idx % len(LINESTYLES)],
                label=rf"$\Omega = {omega_val:.2f}$"
            )

        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_title(TEMP_LABELS.get(tag, tag))
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(loc="best", fontsize=8.5, title=r"Rotation")

    fig.supxlabel(r"$\phi$", fontsize=13)
    fig.supylabel(r"$V_{\mathrm{eff}}(\phi) - V_{\mathrm{eff}}(0)$", fontsize=13)
    fig.suptitle(
        rf"Effective Potential Landscapes for $R = {r_label}$ ($|\phi| \leq {PHI_MAX_INSET}$)",
        fontsize=14
    )
    fig.tight_layout()

    out_file = os.path.join(out_dir, f"Veff_Summary_2x2_R{r_label}.pdf")
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    return f"[OK] R={r_label} | 2x2 Summary -> {out_file}"


# ============================================================
# PARALLEL EXECUTION
# ============================================================
def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    data = discover_veff_files(DATA_DIR)

    if not data:
        print(f"No Veff_O*.csv files found in '{DATA_DIR}'.")
        return

    print(f"Detected radii: {sorted(data.keys(), key=float)}")
    print(f"Launching parallel plotting with {MAX_WORKERS} workers...\n")

    omega_tasks = []
    temp_tasks = []
    grid_tasks = []

    for r_label in sorted(data.keys(), key=float):
        temp_dict = data[r_label]
        grid_tasks.append((r_label, temp_dict, PLOT_DIR))

        by_omega = {}
        for temp_tag, omega_files in temp_dict.items():
            if omega_files:
                omega_tasks.append((r_label, temp_tag, omega_files, PLOT_DIR))
            for omega_val, fpath in omega_files:
                by_omega.setdefault(omega_val, {})[temp_tag] = fpath

        for omega_val, temp_map in sorted(by_omega.items()):
            if len(temp_map) >= 2:
                temp_tasks.append((r_label, omega_val, temp_map, PLOT_DIR))

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = []
        for task in omega_tasks:
            futures.append(executor.submit(task_plot_omega_comparison, task))
        for task in temp_tasks:
            futures.append(executor.submit(task_plot_temp_transition_fixed_omega, task))
        for task in grid_tasks:
            futures.append(executor.submit(task_plot_summary_grid_for_radius, task))

        for future in as_completed(futures):
            try:
                print(future.result())
            except Exception as exc:
                print(f"[ERROR] Plotting task failed: {exc}")

    print(f"\nAll figures saved directly in '{PLOT_DIR}/'.")


if __name__ == "__main__":
    main()