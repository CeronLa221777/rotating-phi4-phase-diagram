#ifndef QFT_PHYSICS_HPP
#define QFT_PHYSICS_HPP

#include <vector>
#include <cstddef>

// Silenciamos los warnings internos de Eigen en GCC durante la compilacion
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wignored-attributes"
#include <Eigen/Dense>
#pragma GCC diagnostic pop

// ======================================================
// Parámetros físicos
// ======================================================
struct PhysicsParameters {
    double R;
    double lambda;
    double m2;
    double Omega;
    int Lmax;
    int Hmax;
    int Nr;
};

// ======================================================
// Datos base espectral Bessel
// ======================================================
struct BesselData {
    int Lmax;
    int Hmax;
    int Nr;

    std::vector<int> l_mode;
    std::vector<std::vector<double>> gamma;
    std::vector<std::vector<double>> k_perp;
    std::vector<double> r_nodes;
    std::vector<double> r_weights;
    
    std::vector<std::vector<Eigen::MatrixXd>> projector_G;
    std::vector<std::vector<Eigen::VectorXd>> projector_G_diag;
    
    std::vector<double> bessel_cache;

    std::size_t num_modes() const {
        return l_mode.size();
    }
};

// ======================================================
// Inicialización base Bessel
// ======================================================
BesselData init_bessel(int Lmax, int Hmax, int Nr, double R);

// ======================================================
// Potencial clásico
// ======================================================
double V0(double phi, const PhysicsParameters& params);

// ======================================================
// Autoenergía térmica local
// ======================================================
double V_HTE_local(int ir, double T, double phi, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Precalculo de Sigma_r (NUEVA FUNCIÓN OPTIMIZADORA)
// ======================================================
std::vector<double> precompute_Sigma_r(double T, double phi, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Construcción matriz Sigma térmica (ACTUALIZADA)
// Recibe el vector de Sigma_r precalculado
// ======================================================
Eigen::MatrixXd build_Sigma_matrix(
    int l, 
    const std::vector<double>& Sigma_r, 
    const PhysicsParameters& params, 
    const BesselData& bdata
);

// ======================================================
// Operador libre M_l,0
// ======================================================
Eigen::VectorXd build_M0_diag(int l, double phi, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Termino de anillos térmico
// ======================================================
double V_thermal_ring(double phi, double T, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Potencial efectivo HTE
// ======================================================
double V_eff(double phi, double T, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Evaluación de fase
// ======================================================
bool is_symmetry_broken(double T, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Temperatura crítica
// ======================================================
double find_Tc(const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Offset térmico
// ======================================================
double compute_V_offset(double T, const PhysicsParameters& params, const BesselData& bdata);

// ======================================================
// Potencial efectivo con offset externo
// ======================================================
double V_eff_offset(double phi, double T, double V_offset, const PhysicsParameters& params, const BesselData& bdata);

#endif // QFT_PHYSICS_HPP