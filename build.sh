g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/discrete_math.cpp -Iinclude -o build/discrete_math.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 -mavx2 src/GF2N.cpp -Iinclude -o build/GF2N.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/GF2N_matrix.cpp -Iinclude -o build/GF2N_matrix.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/sym_space.cpp -Iinclude -o build/sym_space.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/Qfunc.cpp -Iinclude -o build/Qfunc.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/displaced_Qfunc.cpp -Iinclude -o build/displaced_Qfunc.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/states.cpp -Iinclude -o build/states.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/kravchuk.cpp -Iinclude -o build/kravchuk.o

g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/Pauli.cpp -Iinclude -o build/Pauli.o
g++ -c -I ~/dev/macroscopic_correlations/lib/eigen -O3 -ffast-math -march=native -pthread -fopenmp -std=c++23 src/star_product.cpp -Iinclude -o build/star_product.o

ar rcs build/libdiscrete_space.a build/discrete_math.o build/GF2N.o build/GF2N_matrix.o build/sym_space.o build/Qfunc.o build/displaced_Qfunc.o build/states.o build/kravchuk.o build/Pauli.o build/star_product.o

read -p "Press enter to continue"