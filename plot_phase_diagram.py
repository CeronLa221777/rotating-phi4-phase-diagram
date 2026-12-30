import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import re

# ============================================================
# CONFIGURACIÓN ESTÉTICA
# ============================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 11,
    'lines.linewidth': 2,
    'figure.dpi': 300
})

DATA_DIR = "resultados_QFT"
PLOT_DIR = "graficas_QFT"
os.makedirs(PLOT_DIR, exist_ok=True)

# ============================================================
# Procesamiento y Búsqueda
# ============================================================
def process_veff_data(df):
    """Sustrae la energía del origen para tener Veff(phi) - Veff(0)"""
    v0 = df["Veff"].iloc[0]
    df["V_norm"] = df["Veff"] - v0
    return df

def get_available_radii():
    """Escanea la carpeta de resultados y extrae los radios disponibles"""
    folders = glob.glob(os.path.join(DATA_DIR, "R*"))
    radii = []
    for folder in folders:
        name = os.path.basename(folder)
        try:
            R = float(name.replace("R", ""))
            radii.append(R)
        except ValueError:
            pass
    return sorted(radii)

# ============================================================
# GRÁFICA 1: Diagrama de fase múltiples radios
# ============================================================
def plot_phase_diagram_radii():
    radii = get_available_radii()
    if not radii:
        print("No hay radios encontrados")
        return

    plt.figure(figsize=(8, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(radii)))

    for color, R in zip(colors, radii):
        filepath = os.path.join(DATA_DIR, f"R{R:.2f}", "Tc_vs_Omega.csv")
        
        if not os.path.exists(filepath):
            continue

        df = pd.read_csv(filepath)
        tc0 = df.loc[np.isclose(df["Omega"], 0.0), "Tc"].values[0]
        df["Tc_norm"] = df["Tc"] / tc0

        plt.plot(df["Omega"], df["Tc_norm"], marker="o", markersize=3, 
                 color=color, label=rf"$R={R}$")

    plt.xlabel(r"$\Omega$")
    plt.ylabel(r"$T_c(\Omega,R)/T_c(0,R)$")
    plt.title("Phase Diagram for Finite Cylinders")
    plt.grid(alpha=0.4, linestyle="--")
    plt.legend(title="Radius")
    plt.tight_layout()
    
    out_img = os.path.join(PLOT_DIR, "Phase_Diagram_All_Radii.pdf")
    plt.savefig(out_img)
    plt.close()
    
    print(f"✓ Diagrama de fases (Múltiples Radios) guardado en {out_img}")

# ============================================================
# GRÁFICA 2: Diagrama de fase con zonas sombreadas para R=1.0
# ============================================================
def plot_shaded_phase_diagram_R1():
    filepath = os.path.join(DATA_DIR, "R1.00", "Tc_vs_Omega.csv")
    if not os.path.exists(filepath):
        print(f"No se encontró datos para R=1.00 en {filepath}")
        return

    df = pd.read_csv(filepath)
    tc0 = df.loc[np.isclose(df["Omega"], 0.0), "Tc"].values[0]
    df["Tc_norm"] = df["Tc"] / tc0

    plt.figure(figsize=(8, 6))
    
    # Línea principal de transición
    plt.plot(df["Omega"], df["Tc_norm"], color="darkblue", marker=".", linewidth=2.5)
    
    # Sombreado bajo la curva (Fase de Simetría Rota)
    plt.fill_between(df["Omega"], 0, df["Tc_norm"], color="lavender", alpha=0.8, label="Symmetry Broken Phase")
    
    # Sombreado sobre la curva (Fase Simétrica)
    # Usamos 1.02 como límite superior estético, ajustable si es necesario
    upper_limit = 1.02 
    plt.fill_between(df["Omega"], df["Tc_norm"], upper_limit, color="mistyrose", alpha=0.5, label="Symmetric Phase")

    plt.xlabel(r"$\Omega$")
    plt.ylabel(r"$T_c(\Omega)/T_c(0)$")
    plt.title(r"Phase Diagram of the $Z_2$ Symmetry Restoration")
    
    # Ajustar límites de los ejes para replicar la imagen de referencia
    max_omega = df["Omega"].max()
    plt.xlim(0, max_omega)
    plt.ylim(0.86, upper_limit)
    
    plt.grid(alpha=0.4, linestyle="--")
    plt.legend(loc="lower left")
    plt.tight_layout()
    
    out_img = os.path.join(PLOT_DIR, "Phase_Diagram_Shaded_R1.00.pdf")
    plt.savefig(out_img)
    plt.close()
    
    print(f"✓ Diagrama de fases sombreado (R=1.0) guardado en {out_img}")

# ============================================================
# GRÁFICA 3: Paisajes de Potencial Efectivo
# ============================================================
def plot_effective_potentials():
    radii = get_available_radii()
    
    for R in radii:
        folder = os.path.join(DATA_DIR, f"R{R:.2f}")
        # Buscar exclusivamente los archivos evaluados en la Tc base (Omega=0)
        pattern = os.path.join(folder, "Veff_O*_TcBase.csv")
        files = glob.glob(pattern)
        
        if not files:
            continue
            
        plt.figure(figsize=(8, 6))
        
        # Extraer los valores de Omega del nombre del archivo para ordenar y asignar etiquetas
        parsed_files = []
        for f in files:
            basename = os.path.basename(f)
            # Busca el número después de la 'O' y antes de '_TcBase'
            match = re.search(r'Veff_O([0-9.]+)_TcBase', basename)
            if match:
                omega_val = float(match.group(1))
                parsed_files.append((omega_val, f))
        
        # Ordenar por el valor de Omega
        parsed_files.sort()
        colors = plt.cm.plasma(np.linspace(0, 0.9, len(parsed_files)))
        
        for (omega_val, filepath), color in zip(parsed_files, colors):
            df = pd.read_csv(filepath)
            df = process_veff_data(df) # Aplica Veff(phi) - Veff(0)
            
            plt.plot(df["phi"], df["V_norm"], label=rf"$\Omega={omega_val}$", color=color)
        
        # Línea de referencia en cero
        plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        plt.xlabel(r"$\phi$")
        plt.ylabel(r"$V_{\mathrm{eff}}(\phi) - V_{\mathrm{eff}}(0)$")
        plt.title(f"Effective Potential Landscapes for $R={R}$ at $T_c(0, R)$")
        plt.grid(alpha=0.4, linestyle="--")
        plt.legend(title=r"Rotation ($\Omega$)")
        plt.tight_layout()
        
        out_img = os.path.join(PLOT_DIR, f"Veff_Landscape_R{R:.2f}.pdf")
        plt.savefig(out_img)
        plt.close()
        
        print(f"✓ Paisaje de potencial (R={R}) guardado en {out_img}")

# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================
if __name__ == "__main__":
    print("Iniciando generación de gráficas QFT...")
    plot_phase_diagram_radii()
    plot_shaded_phase_diagram_R1()
    plot_effective_potentials()
    print("¡Proceso completado exitosamente!")