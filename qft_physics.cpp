#include "qft_physics.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <omp.h>
#include <boost/math/special_functions/bessel.hpp>
#include <boost/math/quadrature/gauss.hpp>

const double PI = std::acos(-1.0);

// ======================================================
// Inicialización base Bessel
// ======================================================
BesselData init_bessel(int Lmax, int Hmax, int Nr, double R) {
    if(R <= 0.0) {
        throw std::runtime_error("Radio R invalido");
    }
    if(Lmax < 0 || Hmax <= 0 || Nr <= 0) {
        throw std::runtime_error("Parametros de discretizacion invalidos (Lmax, Hmax, Nr)");
    }

    BesselData data;
    data.Lmax = Lmax;
    data.Hmax = Hmax;
    data.Nr   = Nr;

    data.l_mode.resize(Lmax + 1);
    for(int l = 0; l <= Lmax; l++) {
        data.l_mode[l] = l;
    }

    // 1) Ceros de Bessel y denominadores J_{l+1}(gamma_{l,h}) precalculados
    data.gamma.assign(Lmax + 1, std::vector<double>(Hmax, 0.0));
    data.k_perp.assign(Lmax + 1, std::vector<double>(Hmax, 0.0));
    std::vector<std::vector<double>> inv_denom(Lmax + 1, std::vector<double>(Hmax, 0.0));

    #pragma omp parallel for schedule(dynamic)
    for(int l = 0; l <= Lmax; l++) {
        double dl = static_cast<double>(l);
        for(int h = 0; h < Hmax; h++) {
            double zero = boost::math::cyl_bessel_j_zero(dl, h + 1);
            data.gamma[l][h] = zero;
            data.k_perp[l][h] = zero / R;

            double denom = boost::math::cyl_bessel_j(dl + 1.0, zero);
            inv_denom[l][h] = (std::abs(denom) < 1e-14) ? 0.0 : (1.0 / denom);
        }
    }

    // 2) Cuadratura exacta de Gauss-Legendre en [0, R] vía Golub-Welsch
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(Nr, Nr);
    for(int k = 1; k < Nr; k++) {
        double beta = static_cast<double>(k) / std::sqrt(4.0 * k * k - 1.0);
        J(k, k - 1) = beta;
        J(k - 1, k) = beta;
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> gl_solver(J);
    if(gl_solver.info() != Eigen::Success) {
        throw std::runtime_error("Error calculando nodos y pesos de Gauss-Legendre");
    }

    const Eigen::VectorXd& x = gl_solver.eigenvalues();
    const Eigen::MatrixXd& vecs = gl_solver.eigenvectors();

    data.r_nodes.resize(Nr);
    data.r_weights.resize(Nr);
    for(int i = 0; i < Nr; i++) {
        double w_i = 2.0 * vecs(0, i) * vecs(0, i);
        data.r_nodes[i] = 0.5 * R * (x(i) + 1.0);
        data.r_weights[i] = 0.5 * R * w_i;
    }

    // 3) Construcción de proyectores
    data.projector_G.resize(Lmax + 1);
    data.projector_G_diag.resize(Lmax + 1);

    for(int l = 0; l <= Lmax; l++) {
        data.projector_G[l].resize(Nr);
        data.projector_G_diag[l].resize(Nr);
    }

    #pragma omp parallel for collapse(2)
    for(int l = 0; l <= Lmax; l++) {
        for(int ir = 0; ir < Nr; ir++) {
            double r = data.r_nodes[ir];
            double dl = static_cast<double>(l);
            Eigen::VectorXd frac(Hmax);

            for(int h = 0; h < Hmax; h++) {
                if(inv_denom[l][h] == 0.0) {
                    frac(h) = 0.0;
                } else {
                    double numerator = boost::math::cyl_bessel_j(dl, data.k_perp[l][h] * r);
                    frac(h) = numerator * inv_denom[l][h];
                }
            }

            data.projector_G_diag[l][ir] = frac.array().square().matrix();
            data.projector_G[l][ir].noalias() = frac * frac.transpose();
        }
    }

    return data;
}

// ======================================================
// Potencial clásico
// ======================================================
double V0(double phi, const PhysicsParameters& params) {
    return 0.5 * params.m2 * phi * phi + (params.lambda / 24.0) * std::pow(phi, 4);
}

// ======================================================
// Autoenergía térmica local
// ======================================================
double V_HTE_local(int ir, double T, double phi, const PhysicsParameters& params, const BesselData& bdata) {
    double sum_l_h = 0.0;
    int Lsafe = std::min(params.Lmax, bdata.Lmax);
    int Hsafe = std::min(params.Hmax, bdata.Hmax);

    for(int l = -Lsafe; l <= Lsafe; l++) {
        int abs_l = std::abs(l);
        for(int h = 0; h < Hsafe; h++) {
            double kp = bdata.k_perp[abs_l][h];
            double M2 = kp * kp + params.m2 + 0.5 * params.lambda * phi * phi - std::pow(l * params.Omega, 2);
            double denominator = std::sqrt(std::max(M2, 1e-14));
            sum_l_h += bdata.projector_G_diag[abs_l][ir](h) / denominator;
        }
    }
    double Sigma = (params.lambda * T / (4.0 * PI * params.R * params.R)) * sum_l_h;
    return Sigma;
}

// ======================================================
// Precalculo de Sigma_r (NUEVA FUNCIÓN OPTIMIZADORA)
// ======================================================
std::vector<double> precompute_Sigma_r(double T, double phi, const PhysicsParameters& params, const BesselData& bdata) {
    std::vector<double> Sigma_r(params.Nr, 0.0);
    // Bucle secuencial (El paralelismo viene del main)
    for(int ir = 0; ir < params.Nr; ir++) {
        Sigma_r[ir] = V_HTE_local(ir, T, phi, params, bdata);
    }
    return Sigma_r;
}

// ======================================================
// Construcción matriz Sigma térmica (OPTIMIZADA)
// ======================================================
Eigen::MatrixXd build_Sigma_matrix(int l, const std::vector<double>& Sigma_r, const PhysicsParameters& params, const BesselData& bdata) {
    int abs_l = std::abs(l);
    if(abs_l > bdata.Lmax) return Eigen::MatrixXd();

    int Hsafe = std::min(params.Hmax, bdata.Hmax);
    Eigen::MatrixXd Sigma = Eigen::MatrixXd::Zero(Hsafe, Hsafe);

    for(int ir = 0; ir < params.Nr; ir++) {
        double factor = (2.0 / (params.R * params.R)) * bdata.r_weights[ir] * bdata.r_nodes[ir] * Sigma_r[ir];
        Sigma += factor * bdata.projector_G[abs_l][ir].block(0, 0, Hsafe, Hsafe);
    }
    return Sigma;
}

// ======================================================
// Construcción M_l,0
// ======================================================
Eigen::VectorXd build_M0_diag(int l, double phi, const PhysicsParameters& params, const BesselData& bdata) {
    int abs_l = std::abs(l);
    if(abs_l > bdata.Lmax) return Eigen::VectorXd();

    int Hsafe = std::min(params.Hmax, bdata.Hmax);
    Eigen::VectorXd M0 = Eigen::VectorXd::Zero(Hsafe);

    for(int h = 0; h < Hsafe; h++) {
        double kp = bdata.k_perp[abs_l][h];
        double value = kp * kp + params.m2 + 0.5 * params.lambda * phi * phi - std::pow(l * params.Omega, 2);
        M0(h) = std::max(value, 1e-14);
    }
    return M0;
}

// ======================================================
// Termino de anillos (OPTIMIZADO MASIVAMENTE)
// ======================================================
double V_thermal_ring(double phi, double T, const PhysicsParameters& params, const BesselData& bdata) {
    double total_trace_sum = 0.0;

    // PRECALCULO CRITICO: La integral radial Sigma_r no depende de 'l', 
    // por lo tanto la calculamos UNA SOLA VEZ y no 61 veces.
    std::vector<double> Sigma_r = precompute_Sigma_r(T, phi, params, bdata);

    // Bucle secuencial (El paralelismo viene del main)
    for(int l = -params.Lmax; l <= params.Lmax; l++) {
        Eigen::VectorXd M0_diag = build_M0_diag(l, phi, params, bdata);
        
        // Pasamos el vector precalculado
        Eigen::MatrixXd Sigma = build_Sigma_matrix(l, Sigma_r, params, bdata);
        
        Eigen::MatrixXd M0_matrix = M0_diag.asDiagonal().toDenseMatrix();
        Eigen::MatrixXd M1 = Sigma + M0_matrix;
        
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver;
        solver.compute(M1);

        if(solver.info() != Eigen::Success) continue;

        const Eigen::VectorXd& eig = solver.eigenvalues();
        double trace_M1_half = 0.0;
        
        for(int a = 0; a < params.Hmax; a++) {
            trace_M1_half += std::sqrt(std::max(eig(a), 1e-14));
        }

        double trace_sigma_M0 = 0.0;
        for(int h = 0; h < params.Hmax; h++) {
            trace_sigma_M0 += Sigma(h,h) / std::sqrt(M0_diag(h));
        }
        total_trace_sum += trace_M1_half - 0.5 * trace_sigma_M0;
    }
    double result = (T / (2.0 * PI * params.R * params.R)) * total_trace_sum;
    return result;
}

// ======================================================
// Offset
// ======================================================
double compute_V_offset(double T, const PhysicsParameters& params, const BesselData& bdata) {
    return V_thermal_ring(0.0, T, params, bdata);
}

// ======================================================
// Potencial efectivo con offset externo
// ======================================================
double V_eff_offset(double phi, double T, double V_offset, const PhysicsParameters& params, const BesselData& bdata) {
    return V0(phi, params) + V_thermal_ring(phi, T, params, bdata) - V_offset;
}

// ======================================================
// Potencial efectivo HTE
// ======================================================
double V_eff(double phi, double T, const PhysicsParameters& params, const BesselData& bdata) {
    double offset = compute_V_offset(T, params, bdata);
    return V_eff_offset(phi, T, offset, params, bdata);
}

// ======================================================
// Ruptura de simetría (OPTIMIZADO)
// ======================================================
bool is_symmetry_broken(double T, const PhysicsParameters& params, const BesselData& bdata) {
    const int Nphi = 40;
    double minV = 0.0;
    int minIndex = 0;

    // Calculamos el offset UNA SOLA VEZ por temperatura
    double V_offset = compute_V_offset(T, params, bdata);

    for(int i = 0; i < Nphi; i++) {
        double phi = 3.5 * i / (Nphi - 1);
        double V = V_eff_offset(phi, T, V_offset, params, bdata);

        if(i == 0 || V < minV) {
            minV = V;
            minIndex = i;
        }
    }
    return (minIndex > 0 && minV < -1e-8);
}

// ======================================================
// Búsqueda Tc
// ======================================================
double find_Tc(const PhysicsParameters& params, const BesselData& bdata) {
    double T_low = 0.01;
    double T_high = 15.0;
    double tol = 1e-6;

    if(!is_symmetry_broken(T_low, params, bdata)) {
        return 0.0;
    }

    while((T_high - T_low) > tol) {
        double T_mid = 0.5 * (T_low + T_high);
        if(is_symmetry_broken(T_mid, params, bdata)) {
            T_low = T_mid;
        } else {
            T_high = T_mid;
        }
    }

    double Tc = 0.5 * (T_low + T_high);
    // Print ruidoso eliminado para proteger la barra de progreso de OpenMP
    return Tc;
}