// Check FlatMLPClosure against Python: flatmlp_check <sc.txt> <state.txt> <out.txt>
// state.txt: header "dx Re Ca theta ng n" (theta in radians), then n lines "h q" (ghost cells included).
// out.txt: one line per cell, S = -(source added to rhs_q) (zero in the ghost cells).
#include "closures/structured_closure.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: flatmlp_check sc.txt state.txt out.txt\n"; return 1; }
    std::ifstream in(argv[2]);
    Parameters p; int n;
    if (!(in >> p.dx >> p.Re >> p.Ca >> p.theta >> p.ng >> n)) { std::cerr << "flatmlp_check: bad header\n"; return 1; }
    p.We = p.Re * p.Ca;
    Field h(n), q(n), r(n, 0.0);
    for (int i = 0; i < n; ++i) in >> h[i] >> q[i];
    FlatMLPClosure c(argv[1], p);
    std::cout << c.summary();
    c.add_source(r, h, q, p);
    std::ofstream out(argv[3]);
    out << std::setprecision(17);
    for (int i = 0; i < n; ++i) out << -r[i] << '\n';
}
