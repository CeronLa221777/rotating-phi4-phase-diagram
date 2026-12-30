#include "qft_physics.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <filesystem>
#include <chrono>
#include <sstream>
#include <string>
#include <omp.h>

using namespace std;
namespace fs = std::filesystem;

// ======================================================
// Barra de progreso
// ======================================================
void print_progress(const string& task, size_t current, size_t total, double time_sec) {
    int bar_width = 40;
    double progress = static_cast<double>(current) / total;
    int pos = static_cast<int>(bar_width * progress);

    cout << "\r" << task << " [";
    for(int i = 0; i < bar_width; i++) {
        if(i < pos) cout << "█";
        else if(i == pos) cout << "▒";
        else cout << "-";
    }
    cout << "] " << fixed << setprecision(1) << progress * 100.0 
         << "% | " << time_sec << " s" << flush;
}

// ======================================================
// Linspace
// ======================================================
vector<double> linspace(double start, double end, int num) {
    vector<double> values;
    if(num <= 0) return values;
    if(num == 1) {
        values.push_back(start);
        return values;
    }

    double delta = (end - start) / (num - 1);
    for(int i = 0; i < num; i++) {
        values.push_back(start + i * delta);
    }
    return values;
}

// ======================================================
// Formato números
// ======================================================
string fmt_num(double val, int decimals) {
    stringstream ss;
    ss << fixed << setprecision(decimals) << val;
    return ss.str();
}

int main() {
    omp_set_num_threads(omp_get_max_threads());
    fs::create_directories("resultados_QFT");

    // ==================================================
    // CUTOFF MANUAL
    // ==================================================
    const int L_cutoff = 80;
    const int H_cutoff = 80;

    // ==================================================
    // Parámetros físicos
    // ==================================================
    PhysicsParameters params;
    params.R = 1.0;
    params.lambda = 0.5;
    params.m2 = -0.2;
    params.Nr = 200;
    params.Lmax = L_cutoff;
    params.Hmax = H_cutoff;
    params.Omega = 0.0;

    cout << "========================================================\n"
         << " MOTOR QFT: DIAGRAMA DE FASES PRODUCCION\n"
         << "========================================================\n\n"
         << "Cutoff utilizado:\n"
         << "Lmax = " << L_cutoff << "\nHmax = " << H_cutoff << "\n\n"
         << "Hilos OpenMP disponibles: " << omp_get_max_threads() << "\n\n";

    ofstream cutoff_file("resultados_QFT/cutoff_used.txt");
    cutoff_file << "Lmax = " << L_cutoff << "\n" << "Hmax = " << H_cutoff << "\n";
    cutoff_file.close();

    // ==================================================
    // Mallas y Radios a estudiar
    // ==================================================
    vector<double> radios = {1.0, 2.0, 0.5, 0.25};
    vector<double> phi_fine = linspace(0.0, 3.5, 150);

    // ==================================================
    // Procesamiento por radios
    // ==================================================
    for(double R : radios) {
        cout << "\n========================================================\n"
             << " Procesando radio R = " << R << "\n"
             << "========================================================\n";

        PhysicsParameters local_params = params;
        local_params.R = R;

        string folder = "resultados_QFT/R" + fmt_num(R, 2);
        fs::create_directories(folder);

        cout << "Inicializando base espectral...\n";
        BesselData bdata = init_bessel(L_cutoff, H_cutoff, local_params.Nr, R);
        cout << "Base creada. Modos = " << bdata.num_modes() << "\n\n";

        // Malla dinámica corrigiendo el límite de causalidad
        double omega_max = 0.98 / R;
        vector<double> omega_fase = linspace(0.0, omega_max, 35);
        
        // ¡LA CORRECCIÓN!: 5 puntos de prueba dinámicos, escalados al radio actual
        vector<double> omega_test = linspace(0.0, omega_max * 0.95, 5);
        
        vector<double> Tcs(omega_fase.size(), 0.0);

        cout << "Calculando Tc(Omega)...\n";
        auto start_tc = chrono::high_resolution_clock::now();
        size_t completed = 0;

        #pragma omp parallel for schedule(dynamic)
        for(size_t i = 0; i < omega_fase.size(); i++) {
            PhysicsParameters omega_params = local_params;
            omega_params.Omega = omega_fase[i];
            
            // Evaluamos la transición térmica
            Tcs[i] = find_Tc(omega_params, bdata);

            size_t done;
            #pragma omp atomic capture
            done = ++completed;

            if(done % 3 == 0 || done == omega_fase.size()) {
                auto now = chrono::high_resolution_clock::now();
                double elapsed = chrono::duration<double>(now - start_tc).count();
                #pragma omp critical
                {
                    print_progress("Tc R=" + fmt_num(R, 2), done, omega_fase.size(), elapsed);
                }
            }
        }
        cout << "\nTc(Omega) terminado para R=" << R << "\n";

        // Guardar curva Tc
        ofstream tc_file(folder + "/Tc_vs_Omega.csv");
        tc_file << "Omega,Tc\n";
        for(size_t i = 0; i < omega_fase.size(); i++) {
            tc_file << fixed << setprecision(10) << omega_fase[i] << "," << Tcs[i] << "\n";
        }
        tc_file.close();
        cout << "Guardado: " << folder << "/Tc_vs_Omega.csv\n";

        // ==================================================
        // Función exportadora Veff optimizada (¡AHORA PARALELIZADA!)
        // ==================================================
        auto export_veff_curve = [&](double R, double Omega, double T, const string& filename, const BesselData& bdata_ref) {
            PhysicsParameters local = local_params;
            local.Omega = Omega;
            
            double V_offset = compute_V_offset(T, local, bdata_ref);
            vector<double> veff_results(phi_fine.size(), 0.0);

            // ¡Magia de OpenMP aquí! 12 hilos calculando el paisaje a la vez
            #pragma omp parallel for schedule(dynamic)
            for(size_t i = 0; i < phi_fine.size(); i++) {
                veff_results[i] = V_eff_offset(phi_fine[i], T, V_offset, local, bdata_ref);
            }

            ofstream file(filename);
            file << "phi,Veff\n";
            for(size_t i = 0; i < phi_fine.size(); i++) {
                file << fixed << setprecision(10) << phi_fine[i] << "," << veff_results[i] << "\n";
            }
            file.close();
        };

        // ==================================================
        // Paisajes Veff evaluados respecto a Tc
        // ==================================================
        cout << "\nCalculando paisajes Veff...\n";

        PhysicsParameters base_params = local_params;
        base_params.Omega = 0.0;
        double Tc_base = find_Tc(base_params, bdata);
        cout << "Tc base R=" << R << " = " << Tc_base << "\n";

        int curve_done = 0;
        for(double omega : omega_test) {
            // Ya no necesitamos el filtro de seguridad porque omega_test garantiza
            // valores por debajo del límite (omega_max * 0.95).
            
            PhysicsParameters omega_params = local_params;
            omega_params.Omega = omega;
            double Tc_local = find_Tc(omega_params, bdata);
            
            string prefix = folder + "/Veff_O" + fmt_num(omega, 2);

            export_veff_curve(R, omega, Tc_base, prefix + "_TcBase.csv", bdata);
            export_veff_curve(R, omega, Tc_local * 0.7, prefix + "_T0.7Tc.csv", bdata);
            export_veff_curve(R, omega, Tc_local, prefix + "_Tc.csv", bdata);
            export_veff_curve(R, omega, Tc_local * 1.3, prefix + "_T1.3Tc.csv", bdata);

            curve_done++;
            print_progress("Veff R=" + fmt_num(R, 2), curve_done, omega_test.size(), 0.0);
        }
        cout << "\nPaisajes Veff terminados.\n";
        cout << "\nRadio R=" << R << " finalizado.\n";
    }

    cout << "\n========================================================\n"
         << " SIMULACION COMPLETA\n"
         << " Datos disponibles en resultados_QFT/\n"
         << "========================================================\n";

    return 0;
}