import pandas as pd
import matplotlib.pyplot as plt
import os

output_dir = "resultados_QFT"
plt.style.use('seaborn-v0_8-whitegrid')

conv_file = os.path.join(output_dir, "Dynamic_Convergence.csv")

if os.path.exists(conv_file):
    df_conv = pd.read_csv(conv_file)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    cutoff = df_conv["Lmax"].astype(str) + "," + df_conv["Hmax"].astype(str)
    x = range(len(df_conv))
    delta_tc = df_conv["DeltaTc"]
    delta_v = df_conv["DeltaV"]

    # ============================================
    # Escala lineal
    # ============================================
    ax1.plot(x, delta_tc, "ro-", label=r"$\Delta T_c$")
    ax1.plot(x, delta_v, "bo-", label=r"$\Delta V_{eff}$")
    ax1.axhline(1e-4, color="black", linestyle="--", alpha=0.7, label=r"$\epsilon_{Tc}=10^{-4}$")
    ax1.axhline(1e-6, color="gray", linestyle="--", alpha=0.7, label=r"$\epsilon_V=10^{-6}$")
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(cutoff, rotation=45, ha="right")
    ax1.set_xlabel(r"Cutoff $(L_{max},H_{max})$")
    ax1.set_ylabel("Diferencia absoluta")
    ax1.set_title("Convergencia del cutoff")
    ax1.legend()

    # ============================================
    # Escala logarítmica
    # ============================================
    ax2.plot(x, delta_tc.clip(lower=1e-16), "ro-", label=r"$\Delta T_c$")
    ax2.plot(x, delta_v.clip(lower=1e-16), "bo-", label=r"$\Delta V_{eff}$")
    ax2.axhline(1e-4, color="black", linestyle="--", alpha=0.7)
    ax2.axhline(1e-6, color="gray", linestyle="--", alpha=0.7)
    
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cutoff, rotation=45, ha="right")
    ax2.set_xlabel(r"Cutoff $(L_{max},H_{max})$")
    ax2.set_ylabel("Diferencia absoluta (log)")
    ax2.set_title("Convergencia del cutoff (log)")
    ax2.legend()

    plt.tight_layout()
    out_img = os.path.join(output_dir, "Dynamic_Convergence_Plot.png")
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✅ Gráfica dual generada: {out_img}")
else:
    print(f"❌ No se encontró el archivo {conv_file}")