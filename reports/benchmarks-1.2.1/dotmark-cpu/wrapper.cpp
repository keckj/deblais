#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#if defined(BONNEEL)
#include "network_simplex_simple.h"
#elif defined(GRIDOT)
#include <ulmon/ulm_grid_graph.h>
#include <ulmon/ulm_grid_solver.h>
#else
#include <unordered_map>
#include <map>
#include <random>
#include <chrono>
#include <omp.h>
#include "BSP-OT_header_only.h"
#endif

using Count = std::int64_t;
struct Edge {std::int32_t source, target; double mass;};
static_assert(sizeof(Edge) == 16);

std::vector<Count> read_counts(const char* path, int size) {
    std::vector<Count> values(size);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(values.data()), size * sizeof(Count)))
        throw std::runtime_error("image read failed");
    return values;
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int n = std::stoi(argv[1]);
    auto a = read_counts(argv[2], n*n), b = read_counts(argv[3], n*n);
    Count total = std::accumulate(a.begin(), a.end(), Count(0));
    std::ofstream out(argv[4], std::ios::binary);
    auto emit = [&](int i,int j,double w) {
        Edge edge{i,j,w};
        if (w != 0) out.write(reinterpret_cast<const char*>(&edge), sizeof(edge));
    };
    std::vector<int> x, y;
    for (int i=0; i<n*n; ++i) {
        if (a[i]) x.push_back(i);
        if (b[i]) y.push_back(i);
    }
#if defined(BONNEEL)
    using G = lemon::FullBipartiteDigraph;
    using S = lemon::NetworkSimplexSimple<G,Count,Count,Count>;
    Count pairs = Count(x.size())*y.size();
    G graph(x.size(),y.size());
    S solver(graph,true,x.size()+y.size(),pairs);
    std::vector<Count> s,t;
    for (int i : x) s.push_back(a[i]);
    for (int j : y) t.push_back(-b[j]);
    solver.supplyMap(s.data(),s.size(),t.data(),t.size());
    Count arc=0;
    for (int i:x) for (int j:y) {
        Count dx=i/n-j/n, dy=i%n-j%n;
        solver.setCost(graph.arcFromId(arc++),dx*dx+dy*dy);
    }
    if (solver.run()!=S::OPTIMAL) return 3;
    arc=0;
    for (int i:x) for (int j:y) emit(i,j,solver.flow(graph.arcFromId(arc++))/double(total));
#elif defined(GRIDOT)
    using G = lemon::UlmGridGraph<Count,Count>;
    std::vector<Count> supply(a);
    for (auto w:b) supply.push_back(-w);
    G graph({n,n},{n,n},supply);
    lemon::UlmGridSolver<G> solver(graph);
    if (solver.run()!=decltype(solver)::NetSimplex::OPTIMAL) return 3;
    for (G::ArcIt arc(graph);arc!=lemon::INVALID;++arc) {
        auto s=graph.getPos(graph.source(arc,G::RedNode{}));
        auto t=graph.getPos(graph.target(arc,G::BlueNode{}));
        emit(s[0]*n+s[1],t[0]*n+t[1],solver.flow(arc)/double(total));
    }
#else
    BSPOT::Points<2> X(2,x.size()), Y(2,y.size());
    BSPOT::Vec u(x.size()),v(y.size());
    for (int i=0;i<int(x.size());++i) {
        X.col(i) << double(x[i]/n)/n,double(x[i]%n)/n;
        u[i]=double(a[x[i]])/total;
    }
    for (int j=0;j<int(y.size());++j) {
        Y.col(j) << double(y[j]/n)/n,double(y[j]%n)/n;
        v[j]=double(b[y[j]])/total;
    }
    auto plan=BSPOT::computeBSPOTCoupling<2>(X,BSPOT::FromMass(u),Y,BSPOT::FromMass(v));
    for (int row=0;row<plan.outerSize();++row)
        for(BSPOT::Coupling::InnerIterator arc(plan,row);arc;++arc)
            emit(x[arc.row()],y[arc.col()],arc.value());
#endif
    return out ? 0 : 4;
}
