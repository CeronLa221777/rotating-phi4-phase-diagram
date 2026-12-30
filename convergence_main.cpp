#include "qft_physics.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <string>
#include <omp.h>
#include <sys/stat.h>

using namespace std;

// ======================================================
// Barra de progreso
// ======================================================
void print_progress(const string& task, int current, int total, double elapsed) {
    const int width = 40;
    double progress = static_cast<double>(current) / static_cast<double>(total);
    int pos = static_cast<int>(width * progress);

    cout << "\r" << task << " [";
    for(int i = 0; i < width; i++) {
        if(i < pos) cout << "#";
        else if(i == pos) cout << ">";
        else cout << "-";
    }
    cout << "] " << fixed << setprecision(1) << progress * 100.0 
         << "% | " << elapsed << " s" << flush;
}

// ======================================================
// Historial de convergencia
// ======================================================
bool check_stagnation(const vector<double>& history, double tolerance, size_t window = 5) {
    if(history.size() < window) return false;

    auto begin = history.end() - window;
    double max_val = *max_element(begin, history.end());
    double min_val = *min_element(begin, history.end());

    return (fabs(max_val - min_val) < 1e-5 && max_val > tolerance);
}

// ======================================================
// Cronómetro
// ======================================================
double elapsed_seconds(chrono::high_resolution_clock::time_point start) {
    auto now = chrono::high_resolution_clock::now();
    return chrono::duration<double>(now - start).count();
}

// ======================================================
// MAIN
// ======================================================
int main() {
    omp_set_num_threads(omp_get_max_threads());

    string output_dir = "resultados_QFT";
    mkdir(output_dir.c_str(), 0777);

    // ==================================================
    // Parámetros de cutoff
    // ==================================================
    int L_current = 30;
    int H_current = 30;
    int cutoff_step = 5;
    int max_cutoff = 300;

    PhysicsParameters params;
    params.R = 1.0;
    params.lambda = 0.2;
    params.m2 = -0.2;
    params.Nr = 300;
    params.Lmax = L_current;
    params.Hmax = H_current;
    params.Omega = 0.0;

    // ==================================================
    // Mallas
    // ==================================================
    int N_omega = 15;
    vector<double> omegas(N_omega);
    for(int i = 0; i < N_omega; i++) {
        omegas[i] = i * (0.95 / (N_omega - 1));
    }

    int N_phi = 20;
    vector<double> phis(N_phi);
    for(int i = 0; i < N_phi; i++) {
        phis[i] = 0.1 + i * (3.4 / (N_phi - 1));
    }

    double tol_Tc = 1e-4;
    double tol_V = 1e-6;

    vector<double> history_Tc;
    vector<double> history_V;
    vector<double> Tc_old(N_omega, 0.0);
    vector<double> V_old(N_omega * N_phi, 0.0);

    bool converged = false;
    bool stopped_by_error = false;
    bool is_first_iteration = true;

    cout << "\n====================================\n"
         << " MOTOR DE CONVERGENCIA QFT\n"
         << "====================================\n"
         << "Hilos OpenMP: " << omp_get_max_threads() << "\n\n";

    ofstream conv_file(output_dir + "/Dynamic_Convergence.csv");
    if(!conv_file.is_open()) {
        cerr << "ERROR: No se pudo abrir Dynamic_Convergence.csv\n";
        return 1;
    }

    conv_file << "Lmax,Hmax,DeltaTc,DeltaV,TimeBessel,TimeTc,TimeVeff,TimeTotal,Status\n";
    conv_file.flush();

    // ======================================================
    // Ciclo principal de convergencia
    // ======================================================
    while(!converged && !stopped_by_error) {
        params.Lmax = L_current;
        params.Hmax = H_current;

        cout << "\n\n====================================\n"
             << "Nuevo ciclo de convergencia\n"
             << "Lmax = " << L_current << " | Hmax = " << H_current
             << "\n====================================\n";

        auto total_start = chrono::high_resolution_clock::now();

        // 1) Construcción base Bessel
        auto bessel_start = chrono::high_resolution_clock::now();
        BesselData bdata = init_bessel(L_current, H_current, params.Nr, params.R);
        double time_bessel = elapsed_seconds(bessel_start);
        cout << "\n[Bessel] terminado en " << fixed << setprecision(2) << time_bessel << " s\n";

        vector<double> Tc_new(N_omega, 0.0);
        vector<double> V_new(N_omega * N_phi, 0.0);

        // 2) Calculo Tc(Omega)
        auto tc_start = chrono::high_resolution_clock::now();
        int tc_completed = 0;
        cout << "\nCalculando Tc(Omega)...\n";

        #pragma omp parallel for schedule(dynamic)
        for(int i = 0; i < N_omega; i++) {
            PhysicsParameters local = params;
            local.Omega = omegas[i];
            Tc_new[i] = find_Tc(local, bdata);

            int done;
            #pragma omp atomic capture
            done = ++tc_completed;

            #pragma omp critical
            {
                if(done % 2 == 0 || done == N_omega) {
                    print_progress("Tc Omega", done, N_omega, elapsed_seconds(tc_start));
                }
            }
        }

        double time_tc = elapsed_seconds(tc_start);
        cout << "\n[Tc] terminado en " << fixed << setprecision(2) << time_tc << " s\n";

        // 3) Cálculo Veff usando offset precalculado
        auto veff_start = chrono::high_resolution_clock::now();
        cout << "\nCalculando Veff...\n";

        vector<double> offsets(N_omega, 0.0);
        
        #pragma omp parallel for schedule(dynamic)
        for(int i = 0; i < N_omega; i++) {
            PhysicsParameters local = params;
            local.Omega = omegas[i];
            offsets[i] = compute_V_offset(Tc_new[i], local, bdata);
        }

        int veff_total = N_omega * N_phi;
        int veff_completed = 0;

        #pragma omp parallel for schedule(dynamic)
        for(int idx = 0; idx < veff_total; idx++) {
            int i = idx / N_phi;
            int j = idx % N_phi;

            PhysicsParameters local = params;
            local.Omega = omegas[i];
            V_new[idx] = V_eff_offset(phis[j], Tc_new[i], offsets[i], local, bdata);

            int done;
            #pragma omp atomic capture
            done = ++veff_completed;

            #pragma omp critical
            {
                if(done % 10 == 0 || done == veff_total) {
                    print_progress("Veff", done, veff_total, elapsed_seconds(veff_start));
                }
            }
        }

        double time_veff = elapsed_seconds(veff_start);
        cout << "\n[Veff] terminado en " << fixed << setprecision(2) << time_veff << " s\n";

        // 4) Comparación con ciclo anterior
        double max_dTc = 0.0;
        double max_dV = 0.0;

        if(!is_first_iteration) {
            for(int i = 0; i < N_omega; i++) {
                max_dTc = max(max_dTc, fabs(Tc_new[i] - Tc_old[i]));
            }
            for(size_t i = 0; i < V_new.size(); i++) {
                max_dV = max(max_dV, fabs(V_new[i] - V_old[i]));
            }

            history_Tc.push_back(max_dTc);
            history_V.push_back(max_dV);
        }

        bool stagnated_Tc = check_stagnation(history_Tc, tol_Tc);
        bool stagnated_V = check_stagnation(history_V, tol_V);
        string status = "RUNNING";

        if(!is_first_iteration && max_dTc < tol_Tc && max_dV < tol_V) {
            converged = true;
            status = "CONVERGED";
        }

        if(stagnated_Tc || stagnated_V) {
            stopped_by_error = true;
            status = "STAGNATED";
            cout << "\n\n====================================\n"
                 << " ALERTA DE ESTANCAMIENTO\n"
                 << "====================================\n"
                 << "Delta Tc = " << scientific << max_dTc << "\n"
                 << "Delta V = " << max_dV << "\n"
                 << "====================================\n";
        }

        double time_total = elapsed_seconds(total_start);

        // Guardar diagnóstico
        conv_file << L_current << "," << H_current << ","
                  << scientific << setprecision(10) << max_dTc << "," << max_dV << ","
                  << fixed << setprecision(3) << time_bessel << "," << time_tc << ","
                  << time_veff << "," << time_total << "," << status << "\n";
        conv_file.flush();

        cout << "\n\n------------------------------------\n"
             << "Resultado cutoff actual\n"
             << "------------------------------------\n"
             << "Lmax = " << L_current << "\n"
             << "Hmax = " << H_current << "\n"
             << "Delta Tc = " << scientific << max_dTc << "\n"
             << "Delta V = " << max_dV << "\n"
             << "Tiempo total = " << fixed << time_total << " s\n"
             << "Estado = " << status << "\n"
             << "------------------------------------\n";

        Tc_old = Tc_new;
        V_old = V_new;
        is_first_iteration = false;

        if(!converged && !stopped_by_error) {
            if(L_current + cutoff_step > max_cutoff) {
                stopped_by_error = true;
                cout << "\n\n====================================\n"
                     << " LIMITE MAXIMO ALCANZADO\n"
                     << "====================================\n"
                     << "No se alcanzó convergencia antes del cutoff máximo.\n"
                     << "Ultimo cutoff evaluado:\n"
                     << "Lmax = " << L_current << "\n"
                     << "Hmax = " << H_current << "\n"
                     << "====================================\n";
            } else {
                L_current += cutoff_step;
                H_current += cutoff_step;
            }
        }
    }

    conv_file.close();

    ofstream final_file(output_dir + "/convergence_result.txt");
    if(!final_file.is_open()) {
        cerr << "ERROR: No se pudo crear convergence_result.txt\n";
        return 1;
    }

    if(converged) final_file << "STATUS = CONVERGED\n";
    else final_file << "STATUS = FAILED\n";

    final_file << "Lmax = " << L_current << "\n"
               << "Hmax = " << H_current << "\n";

    if(!history_Tc.empty()) {
        final_file << scientific << "Last DeltaTc = " << history_Tc.back() << "\n"
                   << "Last DeltaV = " << history_V.back() << "\n";
    }
    final_file.close();

    cout << "\n====================================\n";
    if(converged) {
        cout << " CONVERGENCIA ALCANZADA\n"
             << "Cutoff final:\n"
             << "Lmax = " << L_current << "\n"
             << "Hmax = " << H_current << "\n";
    } else {
        cout << " MOTOR FINALIZADO SIN CONVERGENCIA\n"
             << "Consultar convergence_result.txt\n";
    }
    cout << "====================================\n";

    return 0;
}