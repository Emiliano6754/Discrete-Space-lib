// Checks the translation from the graph6 format of nauty to the edge list format of data/graphs/, and the random graphs. The latter require genrang and labelg to be compiled in lib/nauty.
// Build and run with CMake from DiscreteSpace/: cmake -S . -B build && cmake --build build && (cd build && ctest -R test_graph_generator --output-on-failure)
#include<algorithm>
#include<cmath>
#include<cstdio>
#include<filesystem>
#include<fstream>
#include<iterator>
#include<numeric>
#include<random>
#include<set>
#include<sstream>
#include<string>
#include<vector>
#include "graph.h"
#include "graph_generator.h"

static int failures = 0;

static void check(const std::string &name, const bool &passed) {
    if (!passed) {
        failures++;
        std::printf("FAIL %s\n", name.c_str());
    }
}

// graph6 encoding, written directly from lib/nauty/formats.txt
static std::string to_graph6(const unsigned int &n, const simple_graph &graph) {
    std::string bits, res(1, static_cast<char>(n + 63));
    for (unsigned int b = 1; b < n; b++)
        for (unsigned int a = 0; a < b; a++)
            bits += graph.get_adj()(a, b) ? '1' : '0';
    while (bits.size() % 6) bits += '0';
    for (std::size_t j = 0; j < bits.size(); j += 6)
        res += static_cast<char>(std::stoi(bits.substr(j, 6), nullptr, 2) + 63);
    return res;
}

// Smallest adjacency matrix over all permutations of the nodes, as an isomorphism test independent of nauty
static unsigned long long brute_force_canonical(const unsigned int &n, const Edge_list &edges) {
    std::vector<unsigned int> order(n);
    std::iota(order.begin(), order.end(), 0);
    unsigned long long smallest = ~0ull;
    do {
        unsigned long long bits = 0;
        for (const auto &[a, b] : edges) {
            const unsigned int low = std::min(order[a], order[b]), high = std::max(order[a], order[b]);
            bits |= 1ull << (high * (high - 1) / 2 + low);
        }
        smallest = std::min(smallest, bits);
    } while (std::next_permutation(order.begin(), order.end()));
    return smallest;
}

static bool is_simple(const unsigned int &n, const Edge_list &edges) {
    return std::set(edges.begin(), edges.end()).size() == edges.size() && std::all_of(edges.begin(), edges.end(), [&](const auto &edge) { return edge.first < edge.second && edge.second < n; });
}

static bool is_connected(const unsigned int &n, const Edge_list &edges) {
    std::vector<unsigned int> component(n);
    std::iota(component.begin(), component.end(), 0);
    for (unsigned int repetition = 0; repetition < n; repetition++)
        for (const auto &[a, b] : edges) component[a] = component[b] = std::min(component[a], component[b]);
    return std::all_of(component.begin(), component.end(), [](const unsigned int &c) { return c == 0; });
}

static void check_random_graphs() {
    Edge_list edges;
    std::vector<Edge_list> graphs, repeated;
    check("engine not initialized", !generate_random_graph(5, 4, true, edges));
    std::vector<unsigned int> seeds = {1, 2, 3};
    set_engine_seed(seeds);

    // Changes of the number of nodes in both directions, including trees and complete graphs
    for (unsigned int n : {8u, 6u, 20u, 2u, 32u, 5u})
        for (unsigned int n_edges : {n - 1, (n * (n - 1) / 2 + n - 1) / 2, n * (n - 1) / 2}) {
            if (n == 32 && n_edges == n - 1) continue; // Slow
            check("fixed edges", generate_random_graph(n, n_edges, true, edges) && edges.size() == n_edges && is_simple(n, edges) && is_connected(n, edges));
        }
    check("not enough edges", !generate_random_graph(6, 4, true, edges));
    check("too many edges", !generate_random_graph(6, 16, false, edges));
    check("general graph without edges", generate_random_graph(6, 0, false, edges) && edges.empty());

    for (bool connected : {true, false})
        for (graph_distribution distribution : {graph_distribution::uniform_edges, graph_distribution::uniform_graphs}) {
            check("set", generate_random_graph_set(7, 200, connected, graphs, distribution) && graphs.size() == 200);
            std::set<unsigned long long> different;
            for (const Edge_list &graph : graphs) {
                check("set graph", is_simple(7, graph) && (!connected || is_connected(7, graph)));
                different.insert(brute_force_canonical(7, graph));
            }
            check("set without isomorphic graphs", different.size() == 200);
        }

    // All the graphs, and more than that
    check("all connected graphs with 5 nodes", generate_random_graph_set(5, 21, true, graphs) && graphs.size() == 21);
    check("more graphs than possible", !generate_random_graph_set(5, 22, true, graphs));

    // Average number of edges and spread for large graphs. The limits are more than 5 standard deviations away
    auto edge_stats = [&](const graph_distribution &distribution) {
        check("large set", generate_random_graph_set(20, 2000, true, graphs, distribution));
        double mean = 0, variance = 0;
        for (const Edge_list &graph : graphs) mean += graph.size() / 2000.0;
        for (const Edge_list &graph : graphs) variance += (graph.size() - mean) * (graph.size() - mean) / 2000.0;
        return std::pair(mean, std::sqrt(variance));
    };
    const auto [mean_edges, spread_edges] = edge_stats(graph_distribution::uniform_edges); // Uniform from 19 to 190
    check("uniform number of edges", std::abs(mean_edges - 104.5) < 6 && std::abs(spread_edges - 49.65) < 3);
    const auto [mean_graphs, spread_graphs] = edge_stats(graph_distribution::uniform_graphs); // Binomial with 190 edges
    check("uniform graphs", std::abs(mean_graphs - 95) < 1 && std::abs(spread_graphs - 6.89) < 0.6);

    set_engine_seed(seeds);
    generate_random_graph_set(12, 100, true, graphs);
    set_engine_seed(seeds);
    generate_random_graph_set(12, 100, true, repeated);
    check("same graphs for the same seeds", graphs == repeated);
}

// Saves small sets in data/graphs/ and removes them afterwards
static void check_saved_graphs() {
    const unsigned int seed = 4294967295u; // Unlikely to be used for real sets
    for (graph_distribution distribution : {graph_distribution::uniform_edges, graph_distribution::uniform_graphs}) {
        const std::filesystem::path path = random_graph_set_path(6, 30, true, distribution, seed);
        if (std::filesystem::exists(path)) {
            check("the test file already exists", false);
            continue;
        }
        auto read = [&]() {
            std::ifstream file(path);
            return std::string(std::istreambuf_iterator<char>(file), {});
        };
        check("save set", save_random_graph_set(6, 30, true, distribution, seed));
        const std::string contents = read();
        check("seed in the file", contents.starts_with("# distribution: ") && contents.find(", seed: 4294967295\n") != std::string::npos);

        // The saved graphs must be the ones generated with that seed
        std::vector<unsigned int> seeds = {seed};
        std::vector<Edge_list> graphs;
        set_engine_seed(seeds);
        generate_random_graph_set(6, 30, true, graphs, distribution);
        unsigned int count = 0;
        for_all_graphs_in_file(path, 6, [&](simple_graph const &graph, unsigned int const &graph_num) {
            simple_graph expected(6, false);
            if (graph_num <= graphs.size()) expected.add_edge_list(graphs[graph_num - 1]);
            bool equal = true;
            for (unsigned int j = 0; j < 6; j++) equal &= graph.get_adj()[j] == expected.get_adj()[j];
            check("saved graph", equal && graph_num == ++count);
        });
        check("number of saved graphs", count == 30);

        // Reproducible regardless of the previous use of the engine
        std::filesystem::remove(path);
        generate_random_graph_set(7, 10, false, graphs);
        save_random_graph_set(6, 30, true, distribution, seed);
        check("reproduced file", read() == contents);
        std::filesystem::remove(path);
        if (std::filesystem::is_empty(path.parent_path())) std::filesystem::remove(path.parent_path());
    }
}

int main() {
    unsigned int n = 0;
    Edge_list edges;
    // Example in formats.txt
    check("formats.txt example", parse_graph6("DQc\n", n, edges) && n == 5 && edges == Edge_list{{0, 2}, {0, 4}, {1, 3}, {3, 4}});
    check("line format", edge_list_to_line(7, edges) == "7: 1,3; 1,5; 2,4; 4,5");
    check("graph without edges", parse_graph6("C?", n, edges) && n == 4 && edges.empty() && edge_list_to_line(1, edges) == "1:");
    check("single node", parse_graph6("@", n, edges) && n == 1 && edges.empty());
    for (const char* invalid : {"", "\n", "DQ", "DQcc", "D c", ">>graph6<<", ":An", "~??"})
        check(std::string("invalid line ") + invalid, !parse_graph6(invalid, n, edges));

    // Random graphs, from the adjacency matrix to graph6, to the edge list format and back
    std::mt19937 engine(1);
    for (unsigned int size = 2; size <= 30; size++)
        for (int repetition = 0; repetition < 20; repetition++) {
            simple_graph graph(size, false), parsed(size, false);
            for (unsigned int a = 0; a < size; a++)
                for (unsigned int b = a + 1; b < size; b++)
                    if (engine() % 20 < static_cast<unsigned int>(repetition)) graph.add_edge(a, b);
            check("parse", parse_graph6(to_graph6(size, graph), n, edges) && n == size);
            parsed.parse_graph_from_line(edge_list_to_line(1, edges));
            bool equal = true;
            for (unsigned int a = 0; a < size; a++) equal &= parsed.get_adj()[a] == graph.get_adj()[a];
            check("round trip with " + std::to_string(size) + " nodes", equal);
        }

    // Whole streams
    std::FILE* file = std::tmpfile();
    std::fputs("B?\nBO\nBW\nBw\n", file);
    std::rewind(file);
    std::ostringstream output;
    check("stream", translate_graph6(file, 3, output) == 4 && output.str() == "1:\n2: 1,3\n3: 1,3; 2,3\n4: 1,2; 1,3; 2,3\n");
    std::rewind(file);
    check("stream with another number of nodes", translate_graph6(file, 4, output) == -1);
    std::fclose(file);

    check_random_graphs();
    check_saved_graphs();

    if (failures) std::printf("%d checks FAILED\n", failures);
    else std::printf("All checks passed\n");
    return failures != 0;
}
