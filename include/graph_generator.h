#ifndef GRAPH_GENERATOR_H
#define GRAPH_GENERATOR_H

#include<vector>
#include<string>
#include<utility>
#include<cstdio> // std::FILE
#include<ostream>
#include<filesystem>
#include "graph.h"

// Initializes the mersenne twister engine with a non-deterministic random seed. Sets engine_initialized to true
void initialize_engine();

// Consumes the given seeds to produce a more spread sequence of 32 bit seeds, which are then fed into the engine. Given a set of seeds, the resulting generated numbers are deterministic. Also sets engine_initialized to true
void set_engine_seed(std::vector<unsigned int> &seeds);

// The random graphs are generated with genrang and labelg from nauty, so they require running "./configure" and "make genrang labelg" in lib/nauty. Their labels are the canonical ones from labelg, so that isomorphic graphs are always returned with the same edges

// Distribution of the random graphs
enum class graph_distribution {
    uniform_edges, // The number of edges is uniformly distributed among all possible values, and all labelled graphs with that number of edges are equally likely
    uniform_graphs // All labelled graphs are equally likely. For large n_nodes, almost all graphs have around half of the possible edges
};

// Generates a random graph of n_nodes nodes with n_edges edges, and returns it in edge_list. All labelled graphs (connected ones, if connected is true) with n_edges edges are equally likely. Edges are returned as std::pairs, where in each pair the lowest numbered node comes first. Requires the random engine to be initialized first. Returns false if the graph could not be generated
bool generate_random_graph(unsigned int const &n_nodes, unsigned int const &n_edges, bool const &connected, Edge_list &edge_list);

// Generates a set of n_graphs random graphs with n_nodes nodes in graphs, without repeated (isomorphic) graphs and in random order. The edges have the lowest numbered node first. Requires the random engine to be initialized first, and its output is deterministic for given seeds.
// Returns false if the set could not be completed, keeping the graphs that were found. This happens if n_graphs is close to the total number of graphs, where it is better to use generate_all_graphs. If n_graphs is a large fraction of the total, the set can't follow the distribution, since there are not enough different graphs with few or many edges
bool generate_random_graph_set(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, std::vector<Edge_list> &graphs, graph_distribution const &distribution = graph_distribution::uniform_edges);

// Returns the path of the file for a set of random graphs saved with save_random_graph_set, data/graphs/distribution/type_q*n_nodes*_*n_graphs*_seed*seed*.txt, where distribution is uniform_edges or uniform_graphs and type is connected or general
std::filesystem::path random_graph_set_path(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, graph_distribution const &distribution, unsigned int const &seed);

// Generates a set of random graphs with generate_random_graph_set, after setting seed as the only seed of the random engine, and saves it in random_graph_set_path. The file has the format of the files in data/graphs/, after a comment with the parameters and the seed. It can be read with for_all_graphs_in_file.
// The set only depends on the parameters, so it can be reproduced from the comment with the same versions of nauty, this code and the C++ standard library. If the file already exists, it is kept. Returns true if the file is available at the end. Sets that could not be completed are not saved
bool save_random_graph_set(unsigned int const &n_nodes, unsigned int const &n_graphs, bool const &connected, graph_distribution const &distribution, unsigned int const &seed);

// Prompts for the parameters of a set of random graphs, with the option of a random seed, and saves it with save_random_graph_set
void generate_random_graph_list();

// Parses a graph from a line in graph6 format, which is the output format of nauty (described in lib/nauty/formats.txt). The edges have the lowest numbered node first, start at 0 and are in lexicographic order. Returns false if the line is not a valid graph6 graph with at most 62 nodes
bool parse_graph6(std::string const &line, unsigned int &n_nodes, Edge_list &edge_list);

// Returns a graph in the edge list format of the files in data/graphs/, "graph_num: a,b; c,d; ...", with nodes starting at 1. It can be read with simple_graph::parse_graph_from_line
std::string edge_list_to_line(unsigned long long const &graph_num, Edge_list const &edge_list);

// Translates all the graphs of n_nodes nodes in graph6_input, with one graph6 graph per line, to the edge list format of the files in data/graphs/ and writes them in output, numbered from 1. Returns the number of graphs, or -1 if a graph is not valid or could not be written
long long translate_graph6(std::FILE* graph6_input, unsigned int const &n_nodes, std::ostream &output);

// Generates all non-isomorphic graphs with n_nodes nodes using geng from nauty, restricted to connected graphs if connected is true, and saves them in data/graphs/connected/ or data/graphs/general/, to be read with for_all_graphs. If the file already exists it is kept, unless overwrite is true. Returns true if the file is available at the end.
// Requires geng to be compiled, by running "./configure" and "make geng" in lib/nauty. The graphs have the same order and labels as the lists from http://combos.org/nauty
bool generate_all_graphs(unsigned int const &n_nodes, bool const &connected, bool const &overwrite = false);

// Prompts for the number of vertices and the type of graphs, and saves all of them with generate_all_graphs
void generate_graph_list();

#endif