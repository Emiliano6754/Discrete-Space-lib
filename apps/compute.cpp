#include<iostream>
#include<fstream>
#include<complex>
#include<vector>
#include<algorithm>
#include<utility> // std::pair
#include<tuple>
#include<bitset> // Print numbers as binary easily
#include<filesystem> // Current directory
#include<chrono> // Timing
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include<sstream>
#include<iomanip> // std::setprecision
#include<string>
#include<csignal> // Graceful exit
#include<cstdint>
#include<cstdio> // std::sscanf
#include<cmath>
#include<memory>
#include<omp.h>
#include<displaced_Qfunc.h>
#include<sym_space.h>
#include<Qfunc.h>
#include<GF2N.h>
#include<discrete_math.h>
#include "graph.h"
#include "graph_state.h"
#include "graph_generator.h"
#include "sym_Q.h"

// Returns the expected value of Sx^r for a graph state given by its adjacency matrix Adj
int exp_val_Sx_r(const unsigned int &n_qubits, const unsigned int &r, GF2N_matrix const &adj) {
    int exp_val = 0;
    unsigned int adj_sums = 0, eta = 0, pairs = 0;
    nested_basis_loop(n_qubits, r, 
    [&] (unsigned int const* const j_vector) {
        adj_sums = eta = pairs = 0;
        for (int l = 0; l < r; l++) {
            adj_sums ^= adj[j_vector[l] - 1]; // Sum of the j_vector rows of Adj (j starts at 1, but the first element in Adj is 0)
            eta ^= 1 << (j_vector[l] - 1); // Sum of the j_vector basis vectors (j starts at 1, but the first basis vector should be 0x1)
        }
        if (adj_sums == 0) {
            pairs = 0;
            for (int m = 1; m < n_qubits; m++) { // Vertex 0 can be skipped: adj_sums == 0 means that it has an even number of neighbors in eta
                for (int k = 1; k <= m; k++) {
                    pairs += get_bit(adj[m], k) * get_bit(eta, m) * get_bit(eta, k);
                }
            }
            exp_val += 1 - 2 * (pairs % 2);
        }
    }
    );
    return exp_val;
}

// Calculates the exact expected values of Sx^r for r = 1, ..., 4 for all graph states with a prompted number of qubits and saves them in the same order as the database
void classify_graphs() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    bool connected = ask_bool("Restrict to connected graphs?");
    const std::filesystem::path cwd = std::filesystem::current_path();
    std::ofstream save_file(cwd.string()+"/data/graphs/Sx_exp_q"+std::to_string(n_qubits)+".txt",std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    if (save_file.is_open()) {
        for_all_graphs(n_qubits, connected,
        [&] (simple_graph const &graph, const unsigned int &graph_num) {
            for (int j = 1; j <= 4; j++) {
                save_file << exp_val_Sx_r(n_qubits, j, graph.get_adj()) << ", ";
            }
            save_file << "\n";
            std::cout << graph_num << "\n";
        }
        );
    } else {
        std::cout << "Could not save expected values" << std::endl;
    }
}

void save_gmnk() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    std::vector<kravchuk_exp> gmnk = get_all_gmnk(n_qubits);
    int num = 0;
    std::string prefix = "gmnk/q" + std::to_string(n_qubits) + "_";
    sym_space_loop(n_qubits, [&] (int const &r, int const &q, int const &p) {
        save_symQfunc(gmnk[p + (q + r * (n_qubits + 1)) * (n_qubits + 1)].as_binom_tensor(), prefix + std::to_string(num) + ".txt");
        num++;
    });
}

void compare_graph_localization() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    bool connected = ask_bool("Restrict to connected graphs?");
    Eigen::Tensor<double, 0> loc;
    Eigen::Tensor<int, 0> loc2;
    
    const std::filesystem::path cwd = std::filesystem::current_path();
    std::ofstream save_file(cwd.string()+"/data/graphs/loc_q"+std::to_string(n_qubits)+".txt",std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    if (save_file.is_open()) {
        auto start = std::chrono::high_resolution_clock::now();
        for_all_graph_states(n_qubits, connected, [&] (graph_state &state, unsigned int const &graph_num) {
            Eigen::Tensor<double, 3> const& symQ = state.get_symQ();
            loc = symQ.square().sum();
            save_file << loc(0) << ", ";
            Eigen::Tensor<int, 3> const& C_A = state.get_characteristic();
            loc2 = C_A.square().sum();
            save_file << loc2(0) << "\n";
            std::cout << graph_num << "\n";
        });
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "Calculating took " << duration.count() << "s" << std::endl;
    } else {
        std::cout << "Could not save localization values" << std::endl;
    }
}

void save_coherent_state_symQ() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    unsigned int const type = ask_unsigned_int("Select coherent state type: 0 for SU(2) coherent, 1 for discrete coherent");
    Eigen::Tensor<double, 3> characteristic, symQ;
    std::string filename;
    double n_x, n_y, n_z, norm;
    unsigned int s, t, u;
    switch(type) {
        case 0:
        std::cout << "Enter a Bloch vector (possibly non-normalized)" << std::endl;
        n_x = parse_double();
        n_y = parse_double();
        n_z = parse_double();
        norm = std::sqrt(n_x * n_x + n_y * n_y + n_z * n_z);
        n_x /= norm;
        n_y /= norm;
        n_z /= norm;
        characteristic = get_Rmnk(n_qubits);
        sym_space_loop(n_qubits, [&] (int const &r, int const &q, int const &p) {
            characteristic(p, q, r) *= std::pow(n_x, (-p + q + r) / 2) * std::pow(n_y, (p + q - r) / 2) * std::pow(n_z, (p - q + r) / 2);
        });
        symQ = characteristic_symQ(n_qubits, qubitstate_size, characteristic).to_cube();
        std::cout << "Enter a filename, without number of qubits and filetype" << std::endl;
        std::cin >> filename;
        save_symQfunc(symQ, filename + "_q" + std::to_string(n_qubits) + ".txt");
        return;
        case 1:
        std::cout << "Enter valid weights of the coherent state" << std::endl;
        s = parse_unsigned_int();
        t = parse_unsigned_int();
        u = parse_unsigned_int();
        // <xi|D^dagger Z^gamma X^eta D|xi> has a factor of 3^(-(p+q+r)/4), besides the sign added up in gmnk
        characteristic = get_gmnk(n_qubits, s, t, u);
        sym_space_loop(n_qubits, [&] (int const &r, int const &q, int const &p) {
            characteristic(p, q, r) *= std::pow(SQRT3, -(p + q + r) / 2);
        });
        symQ = characteristic_symQ(n_qubits, qubitstate_size, characteristic).to_cube();
        filename = "coherent_" + std::to_string(s) + "_" + std::to_string(t) + "_" + std::to_string(u) + "_q" + std::to_string(n_qubits) + ".txt";
        save_symQfunc(symQ, filename);
        return;
        default:
        std::cout << "Non valid coherent type" << std::endl;
        return;
    }
}

void max_displaced_disconnected_graphs_distances() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/disp_dist/complete/";
    std::string max_G_distances_filename = "max_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "max_R_q" + std::to_string(n_qubits) + ".txt";
    std::string max_disp_G_filename = "max_disp_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_disp_R_filename = "max_disp_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_disp_G_file(save_folder + max_disp_G_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_disp_R_file(save_folder + max_disp_R_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double max_G_distance, max_R_distance;
    std::tuple<unsigned int, unsigned int> max_G_parameters, max_R_parameters;


    if (max_G_distances_file.is_open() && max_R_distances_file.is_open() && max_disp_G_file.is_open() && max_disp_R_file.is_open()) {
        for_all_graph_states(
            n_qubits, false, 
            [&](graph_state &state, const unsigned int &graph_num) {
                max_displaced_distances(n_qubits, qubitstate_size, state.get_Qfunc(), state.get_symQ(), max_G_distance, max_R_distance, max_G_parameters, max_R_parameters);
                max_G_distances_file << max_G_distance << "\n";
                max_R_distances_file << max_R_distance << "\n";
                max_disp_G_file << std::get<0>(max_G_parameters) << ", " << std::get<1>(max_G_parameters) << "\n";
                max_disp_R_file << std::get<0>(max_R_parameters) << ", " << std::get<1>(max_R_parameters) << "\n";
                std::cout << graph_num << "\n";
            }
        );
        max_G_distances_file.close();
        max_R_distances_file.close();
        max_disp_G_file.close();
        max_disp_R_file.close();

    } else {
        std::cout << "Could not save minmax results" << std::endl;
    }
}

void max_clifford_disconnected_graphs_distances() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/clif_dist/complete/";
    std::string max_G_distances_filename = "max_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "max_R_q" + std::to_string(n_qubits) + ".txt";
    std::string max_cliff_G_filename = "max_cliff_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_cliff_R_filename = "max_cliff_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_cliff_G_file(save_folder + max_cliff_G_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_cliff_R_file(save_folder + max_cliff_R_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double max_G_distance, max_R_distance;
    std::tuple<unsigned int, unsigned int, unsigned int> max_G_parameters, max_R_parameters;


    if (max_G_distances_file.is_open() && max_R_distances_file.is_open() && max_cliff_G_file.is_open() && max_cliff_R_file.is_open()) {
        for_all_graph_states(
            n_qubits, false, 
            [&](graph_state &state, const unsigned int &graph_num) {
                max_lClifford_distances(n_qubits, qubitstate_size, state.get_operational_state(), max_G_distance, max_R_distance, max_G_parameters, max_R_parameters);
                max_G_distances_file << max_G_distance << "\n";
                max_R_distances_file << max_R_distance << "\n";
                max_cliff_G_file << std::get<0>(max_G_parameters) << ", " << std::get<1>(max_G_parameters) << ", " << std::get<2>(max_G_parameters) << "\n";
                max_cliff_R_file << std::get<0>(max_R_parameters) << ", " << std::get<1>(max_R_parameters) << ", " << std::get<2>(max_R_parameters) << "\n";
                std::cout << graph_num << "\n";
            }
        );
        max_G_distances_file.close();
        max_R_distances_file.close();
        max_cliff_G_file.close();
        max_cliff_R_file.close();

    } else {
        std::cout << "Could not save minmax results" << std::endl;
    }
}

// Set when the user asks to stop with Ctrl+C. Only checked between graphs, so that the saved progress is always made of whole graphs
static volatile std::sig_atomic_t stop_requested = 0;

// Asks for a graceful stop. A second Ctrl+C closes the program immediately
static void request_stop(int signal_number) {
    stop_requested = 1;
    std::signal(signal_number, SIG_DFL);
}

// Computes the total angular momentum S^2 and the squared Hellinger distances to R and to G for all displacements Z^mu of a graph state. This covers all Z^mu X^nu, since X^nu acts on a graph state as Z^(A nu) up to a sign, with A its adjacency matrix. Then, each Z^mu stands for 2^n_qubits equivalent displacements
void displaced_graph_distances_S2(const unsigned int &n_qubits, const unsigned int &qubitstate_size, const simple_graph &graph, const Eigen::Tensor<double, 3> &Rmnk, std::vector<double> &S2, std::vector<double> &R_distance, std::vector<double> &G_distance) {
    S2.resize(qubitstate_size);
    R_distance.resize(qubitstate_size);
    G_distance.resize(qubitstate_size);
    const Eigen::MatrixXd Qfunc = pure_Qfunc_from_operational(n_qubits, qubitstate_size, graph_state(graph).get_operational_state());

    #pragma omp parallel
    {
        Eigen::Tensor<double, 3> sym_Qfunc(n_qubits + 1, n_qubits + 1, n_qubits + 1);
        Eigen::Tensor<double, 3> Gfunc(n_qubits + 1, n_qubits + 1, n_qubits + 1);
        double Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy;

        #pragma omp for
        for (unsigned int mu = 0; mu < qubitstate_size; mu++) {
            get_displaced_symQ(n_qubits, qubitstate_size, Qfunc, mu, 0, sym_Qfunc);
            cartesian_ang_operator_averages(n_qubits, qubitstate_size, sym_Qfunc, Sx, Sy, Sz, Sx2, Sy2, Sz2, SySz, SzSx, SxSy);
            S2[mu] = Sx2 + Sy2 + Sz2;
            get_Gfunc(n_qubits, qubitstate_size, sym_Qfunc, Gfunc);
            R_distance[mu] = hellinger_distance2(sym_Qfunc, Rmnk);
            G_distance[mu] = hellinger_distance2(sym_Qfunc, Gfunc);
        }
    }
}

// Returns a header that identifies the list of graphs in list_path by its number of graphs (also returned in n_graphs) and a hash of its contents, followed by the names of the columns. Used to avoid continuing with the results of a different list. Returns an empty string if the list can't be read
static std::string graph_distances_header(const std::filesystem::path &list_path, unsigned int &n_graphs) {
    std::ifstream list_file(list_path);
    n_graphs = 0;
    if (!list_file.is_open()) {
        return "";
    }
    std::uint64_t hash = 14695981039346656037ull; // FNV-1a
    std::string line;
    while (std::getline(list_file, line)) {
        n_graphs++;
        for (const char &c : line + '\n') {
            if (c != '\r') {
                hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ull;
            }
        }
    }
    std::ostringstream header;
    header << "# graph list: " << n_graphs << " graphs, hash " << std::hex << hash << "\n# graph, mu, avg_cut_rank, S2, H2_R, H2_G\n";
    return header.str();
}

// Returns the number of graphs at the start of the file that were saved completely, and the size in bytes of that part of the file (including the header) in valid_size. Returns -1 if the file does not start with header
static int count_saved_graphs(const std::filesystem::path &save_path, const std::string &header, const unsigned int &qubitstate_size, std::uintmax_t &valid_size) {
    std::ifstream file(save_path, std::ifstream::in|std::ifstream::binary);
    std::string file_header(header.size(), '\0');
    if (!file.read(file_header.data(), header.size()) || file_header != header) {
        return -1;
    }
    std::uintmax_t position = header.size();
    valid_size = position;
    unsigned int n_graphs = 0, next_mu = 0, graph_num, mu;
    std::string line;
    // A line without a line break at the end was interrupted while it was being written
    while (std::getline(file, line) && !file.eof()) {
        if (std::sscanf(line.c_str(), "%u, %u,", &graph_num, &mu) != 2 || graph_num != n_graphs + 1 || mu != next_mu) {
            break;
        }
        position += line.size() + 1;
        next_mu++;
        if (next_mu == qubitstate_size) {
            next_mu = 0;
            n_graphs++;
            valid_size = position;
        }
    }
    return n_graphs;
}

// Runs displaced_graph_distances_S2 for all graphs with a prompted number of qubits and saves the results in data/displaced_S2/graphs/, with a row (graph number, mu, average cut-rank, S^2, H^2_R, H^2_G) for each displacement Z^mu.
// It can be stopped at any moment with Ctrl+C, which finishes the current graph before exiting. If there are previous results, it continues from the last saved graph unless told to start from scratch
void compute_graph_distances_S2() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    bool const connected = ask_bool("Restrict to connected graphs?");
    unsigned int const max_graphs = ask_unsigned_int("Enter the maximum number of graphs to compute in this run, or 0 to compute all the remaining ones");

    const std::filesystem::path data_folder = std::filesystem::current_path() / "data";
    const std::string graph_type = connected ? "connected" : "general";
    const std::filesystem::path list_path = data_folder / "graphs" / graph_type / (std::to_string(n_qubits) + ".txt");
    const std::filesystem::path save_path = data_folder / "displaced_S2" / "graphs" / (graph_type + "_q" + std::to_string(n_qubits) + ".txt");
    unsigned int n_graphs = 0;
    const std::string header = graph_distances_header(list_path, n_graphs);
    if (n_graphs == 0) {
        std::cout << "Could not read any graphs from " << list_path << std::endl;
        return;
    }

    unsigned int saved_graphs = 0;
    bool from_scratch = true;
    std::filesystem::create_directories(save_path.parent_path());
    if (std::filesystem::exists(save_path)) {
        std::uintmax_t valid_size = 0;
        const int count = count_saved_graphs(save_path, header, qubitstate_size, valid_size);
        if (count < 0) {
            std::cout << save_path << " was computed with a different list of graphs, or is not a results file, so it can't be continued" << std::endl;
        } else {
            std::cout << "Found results for " << count << " of " << n_graphs << " graphs in " << save_path << std::endl;
        }
        from_scratch = ask_bool("Delete them and compute everything from scratch?");
        if (!from_scratch) {
            if (count < 0) {
                std::cout << "Nothing was computed. Move or delete the file to continue" << std::endl;
                return;
            }
            saved_graphs = count;
            // Remove the last graph if it was not completely saved
            if (std::filesystem::file_size(save_path) != valid_size) {
                std::cout << "Discarding incomplete results after graph " << saved_graphs << std::endl;
                std::filesystem::resize_file(save_path, valid_size);
            }
        }
    }
    if (saved_graphs == n_graphs) {
        std::cout << "All graphs were already computed" << std::endl;
        return;
    }

    // Binary mode, so that the sizes in count_saved_graphs are right in Windows
    std::ofstream save_file(save_path, std::ofstream::binary | (from_scratch ? std::ofstream::trunc : std::ofstream::app));
    if (from_scratch) {
        save_file << header << std::flush;
    }
    if (!save_file) {
        std::cout << "Could not write to " << save_path << std::endl;
        return;
    }

    const unsigned int last_graph = (max_graphs == 0) ? n_graphs : saved_graphs + std::min(n_graphs - saved_graphs, max_graphs);
    std::cout << "Computing graphs " << saved_graphs + 1 << " to " << last_graph << ". Press Ctrl+C to stop and save the progress" << std::endl;
    stop_requested = 0;
    const auto previous_sigint = std::signal(SIGINT, request_stop);
    const auto previous_sigterm = std::signal(SIGTERM, request_stop);

    const Eigen::Tensor<double, 3> Rmnk = get_Rmnk(n_qubits);
    std::vector<double> S2, R_distance, G_distance;
    const unsigned int first_graph = saved_graphs + 1;
    const auto start = std::chrono::steady_clock::now();
    auto last_print = start;
    bool write_error = false;
    for_all_graphs(n_qubits, connected, [&](simple_graph const &graph, unsigned int const &graph_num) {
        if (stop_requested || write_error || graph_num < first_graph || graph_num > last_graph) {
            return;
        }
        displaced_graph_distances_S2(n_qubits, qubitstate_size, graph, Rmnk, S2, R_distance, G_distance);
        const double avg_rank = std::get<2>(graph.cut_ranks());

        // Write the whole graph at once, to minimize the chances of incomplete results if the program is closed abruptly
        std::ostringstream rows;
        rows << std::setprecision(10);
        for (unsigned int mu = 0; mu < qubitstate_size; mu++) {
            rows << graph_num << ", " << mu << ", " << avg_rank << ", " << S2[mu] << ", " << R_distance[mu] << ", " << G_distance[mu] << "\n";
        }
        save_file << rows.str() << std::flush;
        if (!save_file) {
            write_error = true;
            return;
        }
        saved_graphs = graph_num;

        const auto now = std::chrono::steady_clock::now();
        if (now - last_print > std::chrono::seconds(5)) {
            const double seconds_per_graph = std::chrono::duration<double>(now - start).count() / (graph_num - first_graph + 1);
            std::cout << "Graph " << graph_num << " of " << last_graph << ", about " << std::ceil(seconds_per_graph * (last_graph - graph_num)) << "s left" << std::endl;
            last_print = now;
        }
    });
    std::signal(SIGINT, previous_sigint);
    std::signal(SIGTERM, previous_sigterm);

    if (write_error) {
        std::cout << "Could not write the results of graph " << saved_graphs + 1 << " to " << save_path << ", stopping" << std::endl;
    } else if (stop_requested) {
        std::cout << "Stopped by the user" << std::endl;
    }
    std::cout << "Saved " << saved_graphs << " of " << n_graphs << " graphs in " << save_path << ". Computing took " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "s" << std::endl;
}

int main() {
    compute_graph_distances_S2();

    return 0;
}