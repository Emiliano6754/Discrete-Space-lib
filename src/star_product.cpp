#include "star_product.h"
#include "tetrahedral_frame.h"
#include <algorithm>
#include <map>

using namespace tetra_detail;

SymQTensor sym_Q_star_product(const SymQTensor& a, const SymQTensor& b) {
    int N = qubits(a);
    if (qubits(b) != N) throw std::invalid_argument("symQ sizes differ");
    SymQTensor result(a.dimensions());
    result.setZero();
    if (N == 0) {
        result(0,0,0) = a(0,0,0)*b(0,0,0);
        return result;
    }
    // Layer h holds the action of h dual letters averaged over distinct
    // sites. Multiplying by a collective letter adds a fresh site or hits
    // one of the h occupied sites. Subtract the latter using the local table.
    using Layer = std::map<Counts,SymQTensor>;
    Layer previous;
    SymQTensor base(b.dimensions());
    base.setZero();
    sym_space_loop(N,[&](int m,int n,int k){ base(m,n,k)=b(m,n,k); });
    previous.emplace(Counts{},std::move(base));
    const auto& left = frame().left;
    for (int h=1; h<=N; ++h) {
        Layer next;
        sym_space_loop(h,[&](int m,int n,int k) {
            Counts r = counts(h,m,n,k);
            if (h == N && a(m,n,k) == Complex{}) return;
            int j = int(std::find_if(r.begin(),r.end(),[](int v){return v>0;})-r.begin());
            --r[j];
            auto term = collective(previous.at(r),N,left[j]);
            for (int bletter=0; bletter<4; ++bletter) {
                if (!r[bletter]) continue;
                Counts overlap = r;
                --overlap[bletter];
                for (int dest=0; dest<4; ++dest) {
                    ++overlap[dest];
                    term -= previous.at(overlap)*(double(r[bletter])*left[j](dest,bletter));
                    --overlap[dest];
                }
            }
            term = term * Complex(1.0/(N-h+1));
            if (h == N) result += term*a(m,n,k);
            else {
                ++r[j];
                next.emplace(r,std::move(term));
            }
        });
        previous = std::move(next);
    }
    return result;
}
