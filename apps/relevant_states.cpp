#include<fstream>
#include<iostream>
#include<Eigen/Dense>
#include<filesystem>
#include<chrono>
#include<tuple>
#include<vector>
#include<string>
#include<utility> // std::pair
#include<iomanip> // std::setprecision
#include<states.h>
#include<displaced_Qfunc.h>
#include<Qfunc.h>
#include<Pauli.h>
#include<sym_space.h>
#include<discrete_math.h>
#include<sym_Q.h>

# define M_PI           3.14159265358979323846  /* pi */

void max_coherent_state(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi, double &max_G_distance, double &max_R_distance, std::tuple<unsigned int, unsigned int, unsigned int> &max_G_parameters, std::tuple<unsigned int, unsigned int, unsigned int> &max_R_parameters, const std::string &filename) {
    Eigen::VectorXcd coherent_state = su2_coherent_state(n_qubits, qubitstate_size, theta, phi);
    max_state_lClifford_distances(n_qubits, qubitstate_size, coherent_state, max_G_distance, max_R_distance, max_G_parameters, max_R_parameters, filename);
}

void max_interesting_states() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/clif_dist/";
    std::string max_G_distances_filename = "states_max_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "states_max_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double max_G_distance, max_R_distance;
    std::tuple<unsigned int, unsigned int, unsigned int> max_G_parameters, max_R_parameters;

    
    auto start = std::chrono::high_resolution_clock::now();
    if (max_G_distances_file.is_open() && max_R_distances_file.is_open()) {
        max_coherent_state(n_qubits, qubitstate_size, M_PI/2, 0, max_G_distance, max_R_distance, max_G_parameters, max_R_parameters, "coherent_q"+std::to_string(n_qubits)+".txt");
        max_G_distances_file << max_G_distance << "\n";
        max_R_distances_file << max_R_distance << "\n";
        
        Eigen::VectorXd state = GHZ_state(n_qubits);
        max_state_lClifford_distances(n_qubits, qubitstate_size, state, max_G_distance, max_R_distance, max_G_parameters, max_R_parameters, "GHZ_q"+std::to_string(n_qubits)+".txt");
        max_G_distances_file << max_G_distance << "\n";
        max_R_distances_file << max_R_distance << "\n";
        
        state = cluster_state(n_qubits, qubitstate_size);
        max_state_lClifford_distances(n_qubits, qubitstate_size, state, max_G_distance, max_R_distance, max_G_parameters, max_R_parameters, "cluster_q"+std::to_string(n_qubits)+".txt");
        max_G_distances_file << max_G_distance << "\n";
        max_R_distances_file << max_R_distance << "\n";
        
        state = singlet_state(n_qubits);
        max_state_lClifford_distances(n_qubits, qubitstate_size, state, max_G_distance, max_R_distance, max_G_parameters, max_R_parameters, "singlet_q"+std::to_string(n_qubits)+".txt");
        max_G_distances_file << max_G_distance << "\n";
        max_R_distances_file << max_R_distance << "\n";
        
        state = W_state(n_qubits, qubitstate_size);
        max_state_lClifford_distances(n_qubits, qubitstate_size, state, max_G_distance, max_R_distance, max_G_parameters, max_R_parameters, "W_q"+std::to_string(n_qubits)+".txt");
        max_G_distances_file << max_G_distance << "\n";
        max_R_distances_file << max_R_distance << "\n";

        max_G_distances_file.close();
        max_R_distances_file.close();

    } else {
        std::cout << "Could not save minmax results" << std::endl;
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> duration = end - start;
    std::cout << "Calculating took " << duration.count() << "s" << std::endl;


}

void get_state_distances_Kravchuk(const unsigned int &n_qubits, const unsigned int &qubitstate_size, Eigen::VectorXcd &state, const std::string &prefix, double &distance_G, double &distance_R) {
    const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
    const Eigen::Tensor<double, 3> sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc);
    const Eigen::Tensor<double, 3> Rmnk = get_Rmnk(n_qubits);
    Eigen::Tensor<double, 3> Gfunc(n_qubits+1, n_qubits+1, n_qubits+1);
    Eigen::Tensor<double, 3> Kravchuk_exp(n_qubits+1, n_qubits+1, n_qubits+1);
    get_Kravchuk_expansion_Gfunc(n_qubits, qubitstate_size, sym_Qfunc, Gfunc, Kravchuk_exp);
    save_symQfunc(sym_Qfunc, prefix+"_symQ_q"+std::to_string(n_qubits)+".txt");
    save_symQfunc(Gfunc, prefix+"_Gfunc_q"+std::to_string(n_qubits)+".txt");
    save_symQfunc(Kravchuk_exp, prefix+"_Kravchuk_q"+std::to_string(n_qubits)+".txt");
    distance_G = hellinger_distance2(sym_Qfunc, Gfunc);
    distance_R = hellinger_distance2(sym_Qfunc, Rmnk);
}

void get_state_distances_Kravchuk(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXd &state, const std::string &prefix, double &distance_G, double &distance_R) {
    const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
    const Eigen::Tensor<double, 3> sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc);
    const Eigen::Tensor<double, 3> Rmnk = get_Rmnk(n_qubits);
    Eigen::Tensor<double, 3> Gfunc(n_qubits+1, n_qubits+1, n_qubits+1);
    Eigen::Tensor<double, 3> Kravchuk_exp(n_qubits+1, n_qubits+1, n_qubits+1);
    get_Kravchuk_expansion_Gfunc(n_qubits, qubitstate_size, sym_Qfunc, Gfunc, Kravchuk_exp);
    save_symQfunc(sym_Qfunc, prefix+"_symQ_q"+std::to_string(n_qubits)+".txt");
    save_symQfunc(Gfunc, prefix+"_Gfunc_q"+std::to_string(n_qubits)+".txt");
    save_symQfunc(Kravchuk_exp, prefix+"_Kravchuk_q"+std::to_string(n_qubits)+".txt");
    distance_G = hellinger_distance2(sym_Qfunc, Gfunc);
    distance_R = hellinger_distance2(sym_Qfunc, Rmnk);
}

void expand_coherent_state(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const double &theta, const double &phi, const std::string &prefix, double &G_distance, double &R_distance) {
    Eigen::VectorXcd coherent_state = su2_coherent_state(n_qubits, qubitstate_size, theta, phi);
    get_state_distances_Kravchuk(n_qubits, qubitstate_size, coherent_state, prefix, G_distance, R_distance);
}

void direct_distance_interesting_states() {
    unsigned int n_qubits = ask_unsigned_int("Enter the number of qubits");
    const unsigned int qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/clif_dist/";
    std::string max_G_distances_filename = "states_direct_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "states_direct_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double G_distance, R_distance;
    std::tuple<unsigned int, unsigned int, unsigned int> max_G_parameters, max_R_parameters;
    auto start = std::chrono::high_resolution_clock::now();
    if (max_G_distances_file.is_open() && max_R_distances_file.is_open()) {
        const Eigen::Tensor<double, 3> Rmnk = get_Rmnk(n_qubits);
        Eigen::VectorXcd complex_state = su2_coherent_state(n_qubits, qubitstate_size, M_PI/2, 0);
        Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, complex_state);
        Eigen::Tensor<double, 3> sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc);
        Eigen::Tensor<double, 3> Gfunc = get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc);
        G_distance = hellinger_distance2(sym_Qfunc, Gfunc);
        R_distance = hellinger_distance2(sym_Qfunc, Rmnk);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        Eigen::VectorXd state = GHZ_state(n_qubits);
        Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
        sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc).to_cube();
        Gfunc = get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc);
        G_distance = hellinger_distance2(sym_Qfunc, Gfunc);
        R_distance = hellinger_distance2(sym_Qfunc, Rmnk);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        state = cluster_state(n_qubits, qubitstate_size);
        Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
        sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc).to_cube();
        Gfunc = get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc);
        G_distance = hellinger_distance2(sym_Qfunc, Gfunc);
        R_distance = hellinger_distance2(sym_Qfunc, Rmnk);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        state = singlet_state(n_qubits);
        Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
        sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc).to_cube();
        Gfunc = get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc);
        G_distance = hellinger_distance2(sym_Qfunc, Gfunc);
        R_distance = hellinger_distance2(sym_Qfunc, Rmnk);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        state = W_state(n_qubits, qubitstate_size);
        Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
        sym_Qfunc = get_symQ(n_qubits, qubitstate_size, Qfunc).to_cube();
        Gfunc = get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc);
        G_distance = hellinger_distance2(sym_Qfunc, Gfunc);
        R_distance = hellinger_distance2(sym_Qfunc, Rmnk);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";

        max_G_distances_file.close();
        max_R_distances_file.close();
    } else {
        std::cout << "Could not save distance results" << std::endl;
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> duration = end - start;
    std::cout << "Calculating took " << duration.count() << "s" << std::endl;
}

void expand_interesting_states() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/clif_dist/";
    std::string max_G_distances_filename = "states_max_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "states_max_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double G_distance, R_distance;

    
    auto start = std::chrono::high_resolution_clock::now();
    if (max_G_distances_file.is_open() && max_R_distances_file.is_open()) {
        expand_coherent_state(n_qubits, qubitstate_size, M_PI/3, M_PI/4, "coherent", G_distance, R_distance);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        Eigen::VectorXd state = GHZ_state(n_qubits);
        get_state_distances_Kravchuk(n_qubits, qubitstate_size, state, "GHZ", G_distance, R_distance);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        state = cluster_state(n_qubits, qubitstate_size);
        get_state_distances_Kravchuk(n_qubits, qubitstate_size, state, "cluster", G_distance, R_distance);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        state = singlet_state(n_qubits);
        get_state_distances_Kravchuk(n_qubits, qubitstate_size, state, "singlet", G_distance, R_distance);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";
        
        state = W_state(n_qubits, qubitstate_size);
        get_state_distances_Kravchuk(n_qubits, qubitstate_size, state, "W", G_distance, R_distance);
        max_G_distances_file << G_distance << "\n";
        max_R_distances_file << R_distance << "\n";

        max_G_distances_file.close();
        max_R_distances_file.close();

    } else {
        std::cout << "Could not save minmax results" << std::endl;
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> duration = end - start;
    std::cout << "Calculating took " << duration.count() << "s" << std::endl;


}

// Returns all the states in states.h that exist for n_qubits, together with the names used for their files
std::vector<std::pair<std::string, Eigen::VectorXcd>> get_relevant_states(const unsigned int &n_qubits, const unsigned int &qubitstate_size) {
    std::vector<std::pair<std::string, Eigen::VectorXcd>> states;
    states.emplace_back("coherent_x", su2_coherent_state(n_qubits, qubitstate_size, M_PI/2, 0));
    states.emplace_back("coherent", su2_coherent_state(n_qubits, qubitstate_size, M_PI/3, M_PI/4));
    states.emplace_back("GHZ", GHZ_state(n_qubits).cast<std::complex<double>>());
    states.emplace_back("W", W_state(n_qubits, qubitstate_size).cast<std::complex<double>>());
    // |N,0> is a coherent state, |N,1> is W and |N,N-k> is a displacement of |N,k>
    for (unsigned int k = 2; k <= n_qubits / 2; k++) {
        states.emplace_back("Dicke_" + std::to_string(k), Dicke_state(n_qubits, k, qubitstate_size).cast<std::complex<double>>());
    }
    states.emplace_back("cluster", cluster_state(n_qubits, qubitstate_size).cast<std::complex<double>>());
    if (n_qubits % 2 == 0) {
        states.emplace_back("Dicke_superposition", Dicke_superposition(n_qubits, qubitstate_size).cast<std::complex<double>>());
        states.emplace_back("singlet", singlet_state(n_qubits).cast<std::complex<double>>());
    } else {
        std::cout << "Skipping the Dicke superposition and the singlets, as they require an even number of qubits" << std::endl;
    }
    return states;
}

// Computes the total angular momentum S^2 and the squared Hellinger distances to R and to G of Z^mu X^nu |state>, for all displacements. The results for each displacement are stored in position mu * qubitstate_size + nu
void displaced_distances_S2(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXcd &state, std::vector<double> &S2, std::vector<double> &R_distance, std::vector<double> &G_distance) {
    const unsigned long long n_displacements = static_cast<unsigned long long>(qubitstate_size) * qubitstate_size;
    S2.resize(n_displacements);
    R_distance.resize(n_displacements);
    G_distance.resize(n_displacements);

    const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, state);
    const Eigen::Tensor<double, 3> Rmnk = get_Rmnk(n_qubits);

    #pragma omp parallel
    {
        Eigen::Tensor<double, 3> sym_Qfunc(n_qubits + 1, n_qubits + 1, n_qubits + 1);
        Eigen::Tensor<double, 3> Gfunc(n_qubits + 1, n_qubits + 1, n_qubits + 1);
        double Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy;

        #pragma omp for collapse(2)
        for (unsigned int mu = 0; mu < qubitstate_size; mu++) {
            for (unsigned int nu = 0; nu < qubitstate_size; nu++) {
                const unsigned long long pos = static_cast<unsigned long long>(mu) * qubitstate_size + nu;
                get_displaced_symQ(n_qubits, qubitstate_size, Qfunc, mu, nu, sym_Qfunc);
                // Averages from the P functions of the operators
                cartesian_ang_operator_averages(n_qubits, qubitstate_size, sym_Qfunc, Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy);
                S2[pos] = Sx2 + Sy2 + Sz2;
                get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc, Gfunc);
                R_distance[pos] = hellinger_distance2(sym_Qfunc, Rmnk);
                G_distance[pos] = hellinger_distance2(sym_Qfunc, Gfunc);
            }
        }
    }
}

// Runs displaced_distances_S2 for all the states in states.h and saves the results in data/displaced_S2/, with a file for each state and a row (mu, nu, S^2, H^2_R, H^2_G) for each displacement. The cost grows as 16^n_qubits for each state
void compute_distances_S2() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::vector<std::pair<std::string, Eigen::VectorXcd>> states = get_relevant_states(n_qubits, qubitstate_size);
    const std::filesystem::path save_folder = std::filesystem::current_path() / "data" / "displaced_S2";
    std::filesystem::create_directories(save_folder);
    std::vector<double> S2, R_distance, G_distance;
    for (const auto &[name, state] : states) {
        auto start = std::chrono::high_resolution_clock::now();
        displaced_distances_S2(n_qubits, qubitstate_size, state, S2, R_distance, G_distance);

        const std::filesystem::path filename = save_folder / (name + "_q" + std::to_string(n_qubits) + ".txt");
        std::ofstream save_file(filename, std::ofstream::out|std::ofstream::trunc);
        if (!save_file.is_open()) {
            std::cout << "Could not save " << filename << std::endl;
            return;
        }
        save_file << "# mu, nu, S2, H2_R, H2_G\n" << std::setprecision(12);
        for (unsigned int mu = 0; mu < qubitstate_size; mu++) {
            for (unsigned int nu = 0; nu < qubitstate_size; nu++) {
                const unsigned long long pos = static_cast<unsigned long long>(mu) * qubitstate_size + nu;
                save_file << mu << ", " << nu << ", " << S2[pos] << ", " << R_distance[pos] << ", " << G_distance[pos] << "\n";
            }
        }
        std::chrono::duration<float> duration = std::chrono::high_resolution_clock::now() - start;
        std::cout << name << " took " << duration.count() << "s" << std::endl;
    }
}

// Computes the squared Hellinger distances to R and to G of e^(-i theta n•S / 2) |state>, for theta = pi * t / n_angles with t = 0, ..., n_angles and n = (sin(polar)cos(azimuth), sin(polar)sin(azimuth), cos(polar)), with polar = pi * j / n_polar for j = 0, ..., n_polar and azimuth = pi * l / n_polar for l = 0, ..., 2 * n_polar - 1. As (theta, n) and (2 pi - theta, -n) are the same rotation, this covers all of them. The results are stored in position (t * (n_polar + 1) + j) * 2 * n_polar + l
void rotated_distances(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const Eigen::VectorXcd &state, const unsigned int &n_angles, const unsigned int &n_polar, std::vector<double> &R_distance, std::vector<double> &G_distance) {
    const unsigned int n_azimuth = 2 * n_polar;
    const unsigned int n_rotations = (n_angles + 1) * (n_polar + 1) * n_azimuth;
    R_distance.resize(n_rotations);
    G_distance.resize(n_rotations);
    const Eigen::Tensor<double, 3> Rmnk = get_Rmnk(n_qubits);

    #pragma omp parallel for collapse(3)
    for (unsigned int t = 0; t <= n_angles; t++) {
        for (unsigned int j = 0; j <= n_polar; j++) {
            for (unsigned int l = 0; l < n_azimuth; l++) {
                const double theta = M_PI * t / n_angles, polar = M_PI * j / n_polar, azimuth = M_PI * l / n_polar;
                const Eigen::Vector3d n(std::sin(polar) * std::cos(azimuth), std::sin(polar) * std::sin(azimuth), std::cos(polar));
                const Eigen::VectorXcd rotated_state = global_rotation(n_qubits, theta, n) * state;
                const Eigen::Tensor<double, 3> sym_Qfunc = get_symQ(n_qubits, qubitstate_size, rotated_state);
                const unsigned int pos = (t * (n_polar + 1) + j) * n_azimuth + l;
                R_distance[pos] = hellinger_distance2(sym_Qfunc, Rmnk);
                G_distance[pos] = hellinger_distance2(sym_Qfunc, get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc));
            }
        }
    }
}

// Runs rotated_distances for all the states in states.h and saves the results in data/rotations/, with a file for each state and a row (theta, polar, azimuth, H^2_R, H^2_G) for each rotation. The cost grows as 8^n_qubits for each rotation
void compute_distances_rotations() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    unsigned int const n_angles = ask_unsigned_int("Enter the number of steps for the rotation angle, from 0 to pi");
    unsigned int const n_polar = ask_unsigned_int("Enter the number of steps for the polar angle of the unit vector, from 0 to pi. The azimuth uses the same step, from 0 to 2 pi");
    if (n_angles == 0 || n_polar == 0) {
        std::cout << "The number of steps must be positive" << std::endl;
        return;
    }

    const std::vector<std::pair<std::string, Eigen::VectorXcd>> states = get_relevant_states(n_qubits, qubitstate_size);
    const std::filesystem::path save_folder = std::filesystem::current_path() / "data" / "rotations";
    std::filesystem::create_directories(save_folder);
    std::vector<double> R_distance, G_distance;
    for (const auto &[name, state] : states) {
        auto start = std::chrono::high_resolution_clock::now();
        rotated_distances(n_qubits, qubitstate_size, state, n_angles, n_polar, R_distance, G_distance);

        const std::filesystem::path filename = save_folder / (name + "_q" + std::to_string(n_qubits) + ".txt");
        std::ofstream save_file(filename, std::ofstream::out|std::ofstream::trunc);
        if (!save_file.is_open()) {
            std::cout << "Could not save " << filename << std::endl;
            return;
        }
        save_file << "# theta, polar, azimuth, H2_R, H2_G\n" << std::setprecision(12);
        unsigned int pos = 0;
        for (unsigned int t = 0; t <= n_angles; t++) {
            for (unsigned int j = 0; j <= n_polar; j++) {
                for (unsigned int l = 0; l < 2 * n_polar; l++) {
                    save_file << M_PI * t / n_angles << ", " << M_PI * j / n_polar << ", " << M_PI * l / n_polar << ", " << R_distance[pos] << ", " << G_distance[pos] << "\n";
                    pos++;
                }
            }
        }
        std::chrono::duration<float> duration = std::chrono::high_resolution_clock::now() - start;
        std::cout << name << " took " << duration.count() << "s" << std::endl;
    }
}

int main() {
    compute_distances_rotations();
    
    return 0;
}