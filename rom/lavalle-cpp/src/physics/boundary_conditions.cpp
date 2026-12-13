#include "physics/boundary_conditions.hpp"

#include <cmath>

void apply_periodic_bc(State& s, int ng) {  // PERIODIC
    const int nx = static_cast<int>(s.size()), n = nx - 2 * ng;
    for (int k = 0; k < ng; ++k) {
        const int lo = k, lsrc = n + k;            // left ghost k <- interior cell n - ng + k
        const int hi = ng + n + k, hsrc = ng + k;  // right ghost k <- interior cell k
        s.h[lo] = s.h[lsrc]; s.q[lo] = s.q[lsrc]; s.r[lo] = s.r[lsrc];
        s.h[hi] = s.h[hsrc]; s.q[hi] = s.q[hsrc]; s.r[hi] = s.r[hsrc];
    }
}

void apply_white_noise_bc(State& s, int ng, const ChangNoise& noise, double t, double qscale) {
    const int nx = static_cast<int>(s.size());
    const double inlet = qscale * (1.0 + noise.value(t));
    const double hin = (qscale == 1.0) ? 1.0 : std::cbrt(qscale);  // QINLET
    for (int k=0; k<ng; ++k) {
        s.h[k]=hin; s.q[k]=inlet; s.r[k]=0.0;
    }
    // MATLAB also imposes the inlet state on the first physical cell.
    s.h[ng]=hin; s.q[ng]=inlet; s.r[ng]=0.0;

    const int src = nx-ng-1; // last physical cell
    for (int k=0; k<ng; ++k) {
        const int dst = nx-1-k;
        s.h[dst]=s.h[src]; s.q[dst]=s.q[src]; s.r[dst]=s.r[src];
    }
}
