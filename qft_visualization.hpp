#ifndef QFT_PHYSICS_HPP
#define QFT_PHYSICS_HPP

#include <vector>
#include <cstddef>
#include <Eigen/Dense>

struct PhysicsParameters {
    double R;
    double lambda;
    double m2;
    double Omega;
    int Lmax;
    int Hmax;
    int Nr; 
};

struct BesselData {
    int Lmax;
    int Hmax;
    int Nr;
    
    std::vector<std::vector<double>> k_perp;
    std::vector<std::vector<double>> gamma;
    
    std::vector<double> r_nodes;
    std::vector<double> r_weights;
    
    std::vector<std::vector<Eigen::MatrixXd>> projector_G;
    std::vector<std::vector<Eigen::VectorXd>> projector_G_diag;
};

BesselData init_bessel(int Lmax, int Hmax, int Nr, double R);

double V0(double phi, const PhysicsParameters& params);

double V_thermal_ring(double phi, double T, const PhysicsParameters& params, const BesselData& bdata);

double compute_V_offset(double T, const PhysicsParameters& params, const BesselData& bdata);

double V_eff(double phi, double T, double V_offset, const PhysicsParameters& params, const BesselData& bdata);

bool is_symmetry_broken(double T, const PhysicsParameters& params, const BesselData& bdata);

double find_Tc(const PhysicsParameters& params, const BesselData& bdata);

#endif // QFT_PHYSICS_HPP