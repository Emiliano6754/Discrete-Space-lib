#include "graph_generator.h"
#include<iostream>
#include<random>
#include<algorithm>
#include<bit>
#include<cstdint>
#include<functional>
#include<map>
#include<set>
#include<filesystem>
#include<fstream>
#include<discrete_math.h>

static std::mt19937 random_engine;
static bool engine_initialized = false;

// Initializes the mersenne twister engine with a non-deterministic random seed. Sets engine_initialized to true
void initialize_engine() {
    std::random_device rand_dev;
    random_engine.seed(rand_dev());
    engine_initialized = true;
}

// Consumes the given seeds to produce a more spread sequence of 32 bit seeds, which are then fed into the engine. Given a set of seeds, the resulting generated numbers are deterministic. Also sets engine_initialized to true
void set_engine_seed(std::vector<unsigned int> &seeds) {
    std::seed_seq seq(seeds.begin(), seeds.end());
    random_engine.seed(seq);
    engine_initialized = true;
}

// Number of non-isomorphic graphs with 0, 1, ..., 12 nodes (https://oeis.org/A000088)
static constexpr unsigned long long GENERAL_GRAPH_COUNTS[] = {1, 1, 2, 4, 11, 34, 156, 1044, 12346, 274668, 12005168, 1018997864, 165091172592};
// Number of non-isomorphic connected graphs with 0, 1, ..., 12 nodes (https://oeis.org/A001349)
static constexpr unsigned long long CONNECTED_GRAPH_COUNTS[] = {1, 1, 1, 2, 6, 21, 112, 853, 11117, 261080, 11716571, 1006700565, 164059830476};
static constexpr unsigned int MAX_LIST_NODES = 12;

// Returns the approximate size in bytes of the list of all graphs with n_nodes nodes
static double estimate_list_size(unsigned int const &n_nodes, bool const &connected) {
    const double n_graphs = connected ? CONNECTED_GRAPH_COUNTS[n_nodes] : GENERAL_GRAPH_COUNTS[n_nodes];
    // Most graphs have around half of the edges, with at least 5 characters each, besides the graph number
    return n_graphs * (5.0 * n_nodes * (n_nodes - 1) / 4 + std::to_string(static_cast<unsigned long long>(n_graphs)).size() + 2);
}

// Returns the path of a program from nauty, relative to StabilizerStates as the data folder. Returns an empty string if it is not compiled
static std::string find_nauty_program(std::string const &name) {
    std::filesystem::path program_path = std::filesystem::path("..") / "lib" / "nauty" / name;
    #ifdef _WIN32
        program_path += ".exe";
    #endif
    if (!std::filesystem::exists(program_path)) {
        std::cout << "Could not find " << program_path << ". Run ./configure and make " << name << " in lib/nauty to compile it" << std::endl;
        return "";
    }
    return program_path.string();
}

// Returns the path of the list of all graphs with n_nodes nodes, where for_all_graphs looks for it
static std::filesystem::path graph_list_path(unsigned int const &n_nodes, bool const &connected) {
    return std::filesystem::current_path() / "data" / "graphs" / (connected ? "connected" : "general") / (std::to_string(n_nodes) + ".txt");
}

// Parses a graph from a line in graph6 format, which is the output format of nauty (described in lib/nauty/formats.txt). The edges have the lowest numbered node first, start at 0 and are in lexicographic order. Returns false if the line is not a valid graph6 graph with at most 62 nodes
bool parse_graph6(std::string const &line, unsigned int &n_nodes, Edge_list &edge_list) {
    edge_list.clear();
    const std::size_t length = line.find_last_not_of("\r\n") + 1; // 0 if there is nothing else
    if (length == 0 || line[0] < 63 || line[0] > 63 + 62) {
        return false;
    }
    n_nodes = line[0] - 63;
    const std::size_t n_bits = n_nodes * (n_nodes - 1) / 2;
    if (length != 1 + (n_bits + 5) / 6) {
        return false;
    }
    for (std::size_t j = 1; j < length; j++) {
        if (line[j] < 63 || line[j] > 126) {
            return false;
        }
    }
    // The bits are the upper triangle of the adjacency matrix by columns (0,1), (0,2), (1,2), (0,3), ..., in groups of 6 bits starting from the highest one, with 63 added to each group
    for (unsigned int a = 0; a < n_nodes; a++) {
        for (unsigned int b = a + 1; b < n_nodes; b++) {
            const std::size_t bit = b * (b - 1) / 2 + a;
            if (((line[1 + bit / 6] - 63) >> (5 - bit % 6)) & 1) {
                edge_list.push_back({a, b});
            }
        }
    }
    return true;
}

// Returns a graph in the edge list format of the files in data/graphs/, "graph_num: a,b; c,d; ...", with nodes starting at 1. It can be read with simple_graph::parse_graph_from_line
std::string edge_list_to_line(unsigned long long const &graph_num, Edge_list const &edge_list) {
    std::string line = std::to_string(graph_num) + ":";
    for (std::size_t j = 0; j < edge_list.size(); j++) {
        line += (j == 0) ? " " : "; ";
        line += std::to_string(edge_list[j].first + 1) + "," + std::to_string(edge_list[j].second + 1);
    }
    return line;
}

// Translates all the graphs of n_nodes nodes in graph6_input, with one graph6 graph per line, to the edge list format of the files in data/graphs/ and writes them in output, numbered from 1. Returns the number of graphs, or -1 if a graph is not valid or could not be written
long long translate_graph6(std::FILE* graph6_input, unsigned int const &n_nodes, std::ostream &output) {
    char buffer[512]; // The longest supported graph has 1 + 316 characters, for 62 nodes
    long long n_graphs = 0;
    unsigned int parsed_nodes = 0;
    Edge_list edge_list;
    while (std::fgets(buffer, sizeof(buffer), graph6_input)) {
        if (!parse_graph6(buffer, parsed_nodes, edge_list) || parsed_nodes != n_nodes) {
            return -1;
        }
        n_graphs++;
        output << edge_list_to_line(n_graphs, edge_list) << '\n';
        if (!output) {
            return -1;
        }
    }
    return n_graphs;
}

// Generates all non-isomorphic graphs with n_nodes nodes using geng from nauty, restricted to connected graphs if connected is true, and saves them in data/graphs/connected/ or data/graphs/general/, to be read with for_all_graphs. If the file already exists it is kept, unless overwrite is true. Returns true if the file is available at the end.
// Requires geng to be compiled, by running "./configure" and "make geng" in lib/nauty. The graphs have the same order and labels as the lists from http://combos.org/nauty
bool generate_all_graphs(unsigned int const &n_nodes, bool const &connected, bool const &overwrite) {
    if (n_nodes < 1 || n_nodes > MAX_LIST_NODES) {
        std::cout << "The number of nodes must be between 1 and " << MAX_LIST_NODES << ", there are too many graphs to list otherwise" << std::endl;
        return false;
    }
    const std::filesystem::path list_path = graph_list_path(n_nodes, connected);
    if (std::filesystem::exists(list_path) && !overwrite) {
        std::cout << list_path << " already exists, keeping it" << std::endl;
        return true;
    }

    const std::string geng_path = find_nauty_program("geng");
    if (geng_path.empty()) {
        return false;
    }

    std::filesystem::create_directories(list_path.parent_path());
    const double list_size = estimate_list_size(n_nodes, connected);
    if (std::filesystem::space(list_path.parent_path()).available < 1.1 * list_size) {
        std::cout << "Not enough disk space, the list needs about " << list_size / 1e9 << " GB" << std::endl;
        return false;
    }

    // Write to a temporary file first, so that an interrupted run never leaves an incomplete list in its place
    std::filesystem::path temporary_path = list_path;
    temporary_path += ".tmp";
    std::ofstream list_file(temporary_path, std::ofstream::binary|std::ofstream::trunc);
    if (!list_file.is_open()) {
        std::cout << "Could not write to " << temporary_path << std::endl;
        return false;
    }
    const std::string command = geng_path + (connected ? " -c" : "") + " -q " + std::to_string(n_nodes);
    std::FILE* geng_output = popen(command.c_str(), "r");
    if (geng_output == nullptr) {
        std::cout << "Could not run " << command << std::endl;
        list_file.close();
        std::filesystem::remove(temporary_path);
        return false;
    }
    const long long n_graphs = translate_graph6(geng_output, n_nodes, list_file);
    const int geng_status = pclose(geng_output);
    list_file.close();

    const unsigned long long expected_graphs = connected ? CONNECTED_GRAPH_COUNTS[n_nodes] : GENERAL_GRAPH_COUNTS[n_nodes];
    if (n_graphs < 0 || geng_status != 0 || !list_file || static_cast<unsigned long long>(n_graphs) != expected_graphs) {
        std::cout << "Could not generate the graphs, got " << n_graphs << " out of " << expected_graphs << " from " << command << std::endl;
        std::filesystem::remove(temporary_path);
        return false;
    }
    std::filesystem::rename(temporary_path, list_path);
    std::cout << "Saved " << n_graphs << " graphs in " << list_path << std::endl;
    return true;
}

// Prompts for the number of vertices and the type of graphs, and saves all of them with generate_all_graphs
void generate_graph_list() {
    unsigned int const n_nodes = ask_unsigned_int("Enter the number of vertices");
    bool const connected = ask_bool("Restrict to connected graphs?");
    bool overwrite = false;
    if (n_nodes >= 1 && n_nodes <= MAX_LIST_NODES) {
        if (std::filesystem::exists(graph_list_path(n_nodes, connected))) {
            overwrite = ask_bool("The list already exists. Replace it?");
            if (!overwrite) {
                return;
            }
        }
        const double list_size = estimate_list_size(n_nodes, connected);
        if (list_size > 1e9 && !ask_bool("The list will need about " + std::to_string(static_cast<long long>(list_size / 1e9 + 0.5)) + " GB. Continue?")) {
            return;
        }
    }
    generate_all_graphs(n_nodes, connected, overwrite);
}

// Returns true if the graph is connected. Requires n_nodes <= 32
static bool is_connected(unsigned int const &n_nodes, Edge_list const &edge_list) {
    std::vector<std::uint32_t> neighbors(n_nodes, 0);
    for (auto const &[a, b] : edge_list) {
        neighbors[a] |= 1u << b;
        neighbors[b] |= 1u << a;
    }
    std::uint32_t visited = 1, pending = 1;
    while (pending) {
        const unsigned int node = std::countr_zero(pending);
        pending &= pending - 1;
        const std::uint32_t new_nodes = neighbors[node] & ~visited;
        visited |= new_nodes;
        pending |= new_nodes;
    }
    return static_cast<unsigned int>(std::popcount(visited)) == n_nodes;
}

// Samples n_graphs independent random graphs with genrang, restricted to connected graphs if connected is true, and calls operate_graph(edge_list) for each of them after canonically labelling them. type is the genrang option that determines the distribution, either -e* for a fixed number of edges or -P* for a fixed edge probability. Returns false if the graphs could not be generated
static bool sample_graphs(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, std::string const &type, std::function<void(Edge_list const&)> const &operate_graph) {
    // Largest number of graphs sampled at once, and total number of graphs to sample before giving up if none of them is connected
    constexpr unsigned long long MAX_BATCH = 1000000, MAX_FAILED_SAMPLES = 100000000;
    static const std::string genrang_path = find_nauty_program("genrang"), labelg_path = find_nauty_program("labelg");
    if (genrang_path.empty() || labelg_path.empty()) {
        return false;
    }
    unsigned long long accepted = 0, sampled = 0;
    char buffer[512];
    Edge_list edge_list;
    unsigned int parsed_nodes = 0;
    while (accepted < n_graphs) {
        // genrang can't be restricted to connected graphs, so sample more graphs according to the fraction of connected graphs found so far and discard the rest
        const unsigned long long missing = n_graphs - accepted;
        unsigned long long batch = missing;
        if (sampled > 0) {
            batch = (accepted > 0) ? missing * sampled / accepted + 1 : 10 * sampled;
        }
        batch = std::min(std::max(batch, missing), MAX_BATCH);

        // genrang accepts seeds up to 2^31 - 1
        const std::string command = genrang_path + " -q -g " + type + " -S" + std::to_string(random_engine() >> 1) + " " + std::to_string(n_nodes) + " " + std::to_string(batch) + " | " + labelg_path + " -q";
        std::FILE* output = popen(command.c_str(), "r");
        if (output == nullptr) {
            std::cout << "Could not run " << command << std::endl;
            return false;
        }
        unsigned long long read_graphs = 0;
        bool valid = true;
        // Read all the output even if there are enough graphs, so that the programs finish normally
        while (std::fgets(buffer, sizeof(buffer), output)) {
            valid = valid && parse_graph6(buffer, parsed_nodes, edge_list) && parsed_nodes == n_nodes;
            read_graphs++;
            if (valid && accepted < n_graphs && (!connected || is_connected(n_nodes, edge_list))) {
                accepted++;
                operate_graph(edge_list);
            }
        }
        if (pclose(output) != 0 || !valid || read_graphs != batch) {
            std::cout << "Could not generate random graphs with " << command << std::endl;
            return false;
        }
        sampled += batch;
        if (accepted == 0 && sampled >= MAX_FAILED_SAMPLES) {
            std::cout << "Could not find connected graphs with " << n_nodes << " nodes after " << sampled << " samples" << std::endl;
            return false;
        }
    }
    return true;
}

// Checks the parameters that are common to all random graphs
static bool check_random_parameters(unsigned int const &n_nodes) {
    if (!engine_initialized) {
        std::cout << "Engine not initialized" << std::endl;
        return false;
    }
    if (n_nodes < 2 || n_nodes > 32) {
        std::cout << "The number of nodes must be between 2 and 32" << std::endl;
        return false;
    }
    return true;
}

// Generates a random graph of n_nodes nodes with n_edges edges, and returns it in edge_list. All labelled graphs (connected ones, if connected is true) with n_edges edges are equally likely. Edges are returned as std::pairs, where in each pair the lowest numbered node comes first. Requires the random engine to be initialized first. Returns false if the graph could not be generated
bool generate_random_graph(unsigned int const &n_nodes, unsigned int const &n_edges, bool const &connected, Edge_list &edge_list) {
    edge_list.clear();
    if (!check_random_parameters(n_nodes)) {
        return false;
    }
    if ((connected && n_edges < n_nodes - 1) || n_edges > n_nodes * (n_nodes - 1) / 2) {
        std::cout << n_edges << " are not enough or excessive edges for a " << (connected ? "connected " : "") << "graph with " << n_nodes << " nodes" << std::endl;
        return false;
    }
    return sample_graphs(n_nodes, 1, connected, "-e" + std::to_string(n_edges), [&](Edge_list const &sample) { edge_list = sample; });
}

// Generates a set of n_graphs random graphs with n_nodes nodes in graphs, without repeated (isomorphic) graphs and in random order. The edges have the lowest numbered node first. Requires the random engine to be initialized first, and its output is deterministic for given seeds.
// Returns false if the set could not be completed, keeping the graphs that were found. This happens if n_graphs is close to the total number of graphs, where it is better to use generate_all_graphs. If n_graphs is a large fraction of the total, the set can't follow the distribution, since there are not enough different graphs with few or many edges
bool generate_random_graph_set(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, std::vector<Edge_list> &graphs, graph_distribution const &distribution) {
    constexpr unsigned int MAX_FAILED_ROUNDS = 100;
    graphs.clear();
    if (!check_random_parameters(n_nodes)) {
        return false;
    }
    if (n_nodes <= MAX_LIST_NODES && n_graphs > (connected ? CONNECTED_GRAPH_COUNTS[n_nodes] : GENERAL_GRAPH_COUNTS[n_nodes])) {
        std::cout << "There are less than " << n_graphs << (connected ? " connected" : "") << " graphs with " << n_nodes << " nodes" << std::endl;
        return false;
    }
    std::uniform_int_distribution<unsigned int> edges_dist(connected ? n_nodes - 1 : 0, n_nodes * (n_nodes - 1) / 2);

    // The graphs are canonically labelled, so two graphs are isomorphic only if their edges are the same
    std::set<Edge_list> found_graphs;
    auto add_graph = [&](Edge_list const &edge_list) {
        if (found_graphs.insert(edge_list).second) {
            graphs.push_back(edge_list);
        }
    };
    unsigned int failed_rounds = 0;
    bool completed = true;
    // Each round samples as many graphs as there are missing, so that repeated graphs are replaced by new samples of the whole distribution
    while (graphs.size() < n_graphs && completed) {
        const std::size_t previous_size = graphs.size();
        const unsigned int missing = n_graphs - previous_size;
        if (distribution == graph_distribution::uniform_edges) {
            std::map<unsigned int, unsigned int> edge_counts; // Number of graphs to sample for each number of edges
            for (unsigned int j = 0; j < missing; j++) {
                edge_counts[edges_dist(random_engine)]++;
            }
            for (auto const &[n_edges, count] : edge_counts) {
                completed = completed && sample_graphs(n_nodes, count, connected, "-e" + std::to_string(n_edges), add_graph);
            }
        } else {
            completed = sample_graphs(n_nodes, missing, connected, "-P1/2", add_graph);
        }
        failed_rounds = (graphs.size() == previous_size) ? failed_rounds + 1 : 0;
        if (failed_rounds == MAX_FAILED_ROUNDS) {
            std::cout << "Could only find " << graphs.size() << " of " << n_graphs << " different graphs with " << n_nodes << " nodes. Use generate_all_graphs to get all of them" << std::endl;
            completed = false;
        }
    }
    // The graphs were sampled in order of their number of edges
    std::shuffle(graphs.begin(), graphs.end(), random_engine);
    return completed;
}

// Returns the name of the distribution, used for its folder and in the saved files
static std::string distribution_name(graph_distribution const &distribution) {
    return (distribution == graph_distribution::uniform_edges) ? "uniform_edges" : "uniform_graphs";
}

// Returns the path of the file for a set of random graphs saved with save_random_graph_set, data/graphs/distribution/type_q*n_nodes*_*n_graphs*_seed*seed*.txt, where distribution is uniform_edges or uniform_graphs and type is connected or general
std::filesystem::path random_graph_set_path(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, graph_distribution const &distribution, unsigned int const &seed) {
    const std::string filename = std::string(connected ? "connected" : "general") + "_q" + std::to_string(n_nodes) + "_" + std::to_string(n_graphs) + "_seed" + std::to_string(seed) + ".txt";
    return std::filesystem::current_path() / "data" / "graphs" / distribution_name(distribution) / filename;
}

// Generates a set of random graphs with generate_random_graph_set, after setting seed as the only seed of the random engine, and saves it in random_graph_set_path. The file has the format of the files in data/graphs/, after a comment with the parameters and the seed. It can be read with for_all_graphs_in_file.
// The set only depends on the parameters, so it can be reproduced from the comment with the same versions of nauty, this code and the C++ standard library. If the file already exists, it is kept. Returns true if the file is available at the end. Sets that could not be completed are not saved
bool save_random_graph_set(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, graph_distribution const &distribution, unsigned int const &seed) {
    const std::filesystem::path set_path = random_graph_set_path(n_nodes, n_graphs, connected, distribution, seed);
    if (std::filesystem::exists(set_path)) {
        std::cout << set_path << " already exists, keeping it" << std::endl;
        return true;
    }
    std::vector<unsigned int> seeds = {seed};
    set_engine_seed(seeds);
    std::vector<Edge_list> graphs;
    if (!generate_random_graph_set(n_nodes, n_graphs, connected, graphs, distribution)) {
        std::cout << "The set was not saved" << std::endl;
        return false;
    }

    // Write to a temporary file first, so that an interrupted run never leaves an incomplete set in its place
    std::filesystem::create_directories(set_path.parent_path());
    std::filesystem::path temporary_path = set_path;
    temporary_path += ".tmp";
    std::ofstream set_file(temporary_path, std::ofstream::binary|std::ofstream::trunc);
    set_file << "# distribution: " << distribution_name(distribution) << ", type: " << (connected ? "connected" : "general") << ", nodes: " << n_nodes << ", graphs: " << n_graphs << ", seed: " << seed << "\n";
    for (std::size_t j = 0; j < graphs.size(); j++) {
        set_file << edge_list_to_line(j + 1, graphs[j]) << "\n";
    }
    set_file.close();
    if (!set_file) {
        std::cout << "Could not write to " << temporary_path << std::endl;
        std::filesystem::remove(temporary_path);
        return false;
    }
    std::filesystem::rename(temporary_path, set_path);
    std::cout << "Saved " << graphs.size() << " graphs in " << set_path << std::endl;
    return true;
}

// Prompts for the parameters of a set of random graphs, with the option of a random seed, and saves it with save_random_graph_set
void generate_random_graph_list() {
    unsigned int const n_nodes = ask_unsigned_int("Enter the number of vertices");
    bool const connected = ask_bool("Restrict to connected graphs?");
    unsigned int const n_graphs = ask_unsigned_int("Enter the number of graphs");
    bool const uniform_graphs = ask_bool("Make all graphs equally likely, instead of a uniform number of edges?");
    unsigned int seed = ask_unsigned_int("Enter the seed, or 0 to use a random one");
    std::random_device rand_dev;
    while (seed == 0) {
        seed = rand_dev();
    }
    save_random_graph_set(n_nodes, n_graphs, connected, uniform_graphs ? graph_distribution::uniform_graphs : graph_distribution::uniform_edges, seed);
}
