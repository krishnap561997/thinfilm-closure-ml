#pragma once
#include "core/state.hpp"
#include "forcing/chang_noise.hpp"

// qscale (QINLET): inlet Nusselt state of flux qscale, h = qscale^(1/3), q = qscale (1 + F); qscale = 1 is the old BC.
void apply_white_noise_bc(State& s, int ng, const ChangNoise& noise, double t, double qscale = 1.0);

// PERIODIC: fill ng ghost cells on each side from the opposite end of the interior.
void apply_periodic_bc(State& s, int ng);
