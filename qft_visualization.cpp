#include "qft_physics.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <filesystem>
#include <chrono>
#include <sstream>
#include <omp.h>

using namespace std;

// Barra de progreso unificada
void print_progress(const string& task, int current, int total, double time_sec) {
    int bar_width = 40;
    float progress = static_cast<float>(current) / total;
    int pos = bar_width * progress;
    
    cout << "\r" << task << " [";
    for (int i = 0; i < bar_width; ++i) {
        if (i < pos) cout << "█";
        else if (i == pos) cout << "▒";
        else cout << "-";
    }
    cout << "] " << int(progress * 100.0) << "% | " 
         << fixed << setprecision(1) << time_sec << "s " << flush;
}

vector<double> linspace(double start, double end, int num) {
    vector<double> values;
    if (num <= 0) return values;
    if (num == 1) { values.push_back(start); return values; }
    double delta = (end - start) / (num - 1);
    for (int i = 0; i < num; i++) values.push_back(start + delta * i);
    return values;
}

// Helper para formatear los nombres de archivo exactamente como los pide Python
string fmt_num(double val, int decimals) {
    stringstream ss;
    ss << fixed << setprecision(decimals) << val;
    return ss.str();
}

int main() {
    omp_set_num_threads(omp_get_max_threads()); 
    filesystem::create_directories("resultados_QFT");

    // =================================================================
    // 1. PARÁMETROS FÍSICOS Y CUTOFF
    // =================================================================
    int L_converged = 150; // <--- MODIFICAR cuando termine la convergencia
    
    PhysicsParameters params;
    params.R = 1.0;
    params.lambda = 0.2;
    params.m2 = -0.2;
    params.Nr = 200; // Gauss-Legendre (Fijo)

    cout << "========================================================\n";
    cout << " MOTOR QFT: DIAGRAMA DE FASES Y POTENCIALES\n";
    cout << "========================================================\n";
    cout << "-> Inicializando base espectral (L=" << L_converged << ")...\n";
    
    BesselData bdata = init_bessel(L_converged, L_converged, params.Nr, params.R);
    cout << "-> Modos Bessel cacheados: " << bdata.num_modes() << "\n\n";

    // Mallas unificadas
    vector<double> omega_fase = linspace(0.0, 0.98, 60); 
    vector<double> phi_fine = linspace(0.0, 3.5, 150);

    // =================================================================
    // 2. DIAGRAMA DE FASE (Tc vs Omega)
    // =================================================================
    vector<double> Tcs(omega_fase.size(), 0.0);
    auto start_tc = chrono::high_resolution_clock::now();
    int tc_completed = 0;
    
    cout << "Calculando Diagrama de Fase [" << omega_fase.size() << " puntos]...\n";
    
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < omega_fase.size(); i++) {
        PhysicsParameters local = params;
        local.Omega = omega_fase[i];
        Tcs[i] = find_Tc(local, bdata); 
        
        #pragma omp atomic
        tc_completed++;
        
        if (omp_get_thread_num() == 0) {
            auto current = chrono::high_resolution_clock::now();
            double elapsed = chrono::duration<double>(current - start_tc).count();
            print_progress("Progreso Tc", tc_completed, omega_fase.size(), elapsed);
        }
    }
    cout << "\n-> Diagrama de fase completado.\n\n";

    ofstream out_tc("resultados_QFT/Tc_vs_Omega.csv");
    out_tc << "Omega,Tc\n";
    for (size_t i = 0; i < omega_fase.size(); i++) {
        out_tc << fixed << setprecision(8) << omega_fase[i] << "," << Tcs[i] << "\n";
    }
    out_tc.close();

    // =================================================================
    // EXPORTADOR PERSONALIZADO PARA PYTHON
    // =================================================================
    // Esta función evalúa V_eff y guarda el CSV con el nombre exacto que elegimos
    auto export_veff_curve = [&](double w, double T, const string& filename) {
        ofstream out("resultados_QFT/" + filename);
        out << "phi,Veff\n";
        PhysicsParameters local = params;
        local.Omega = w;
        for (double p : phi_fine) {
            out << fixed << setprecision(8) << p << "," << V_eff(p, T, local, bdata) << "\n";
        }
        out.close();
    };

    // =================================================================
    // 3. CURVAS DEL POTENCIAL: 7 OMEGAS @ Tc
    // =================================================================
    vector<double> omegas_7 = {0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9};
    cout << "Evaluando Paisajes Veff (7 Omegas a Tc)...\n";
    
    for (size_t i = 0; i < omegas_7.size(); i++) {
        double w = omegas_7[i];
        PhysicsParameters local = params;
        local.Omega = w;
        double Tc_exact = find_Tc(local, bdata);
        
        // Exportar con 2 decimales para coincidir con python: Veff_O0.00_Tc.csv
        string fname = "Veff_O" + fmt_num(w, 2) + "_Tc.csv";
        export_veff_curve(w, Tc_exact, fname);
        
        print_progress("Progreso 7 Omegas", i + 1, omegas_7.size(), 0.0);
    }
    cout << "\n\n";

    // =================================================================
    // 4. CURVAS DEL POTENCIAL: VARIACIONES DE TEMPERATURA (0.7, 1.0, 1.3) Tc
    // =================================================================
    vector<double> omegas_temp = {0.0, 0.8};
    cout << "Evaluando Variaciones de Temperatura (0.7Tc, Tc, 1.3Tc)...\n";
    
    for (size_t i = 0; i < omegas_temp.size(); i++) {
        double w = omegas_temp[i];
        PhysicsParameters local = params;
        local.Omega = w;
        double Tc_exact = find_Tc(local, bdata);
        
        // Formato para Python: Veff_O0.0_T0.7.csv
        string w_str = fmt_num(w, 1);
        export_veff_curve(w, Tc_exact * 0.7, "Veff_O" + w_str + "_T0.7.csv");
        export_veff_curve(w, Tc_exact,       "Veff_O" + w_str + "_Tc.csv");
        export_veff_curve(w, Tc_exact * 1.3, "Veff_O" + w_str + "_T1.3.csv");
        
        print_progress("Progreso Temp Var", i + 1, omegas_temp.size(), 0.0);
    }

    cout << "\n\n========================================================\n";
    cout << " SIMULACIÓN TERMINADA. Datos listos para Python.\n";
    cout << "========================================================\n";

    return 0;
}