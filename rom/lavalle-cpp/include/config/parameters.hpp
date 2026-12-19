#pragma once

#include <string>

struct InputParameters
{
    // Forcing
    double fcut_dim = 0.0;
    int MNOISE = 0;
    double F0_noise = 0.0;
    // QINLET (11 Dec 2026): optional inlet flux factor; the inlet is the Nusselt state of flux q_inlet_scale
    // (h = q_inlet_scale^(1/3), q = q_inlet_scale (1 + F)), to match a DNS whose grid inlet carries q < 1. Default 1 = old path.
    double q_inlet_scale = 1.0;
    // NOISESEED (12 Dec 2026): seed of the Chang inlet noise; default 1 = all earlier runs.
    unsigned noise_seed = 1;
    // PERIODIC (12 Dec 2026): periodic box instead of inlet/outlet (Paper 1 periodic validation).
    // Initial state h = 1 + init_amp cos(2 pi init_nwaves x / L), q = h^3, r = sqrt(h/We) h_x.
    // Uses periodic_ng wrapped ghost cells so every stencil (closure Gaussians, offsets) sees periodic data.
    int periodic = 0;
    double init_amp = 0.0;
    int init_nwaves = 1;
    // SUBSEED (14 Dec 2026): + init_sub_amp cos(2 pi x / L), the box's longest mode (seeds the subharmonic /
    // coarsening of an init_nwaves > 1 box, as grid noise does in the DNS). Default 0: initial state unchanged.
    double init_sub_amp = 0.0;
    // SOLITARY (18 Dec 2026): single-hump solitary-wave runs in a periodic box (Paper 1 C2 time-march).
    // init_hump_amp > 0: initial h = 1 + A exp(-((x - L/2)/W)^2) (W = init_hump_width), q = h^3, replacing the
    // cosine start. damp_width > 0: after every step, (h, q, r) relax towards (1, 1, 0) at rate damp_rate in a band
    // of that width centred half a box from the crest (moves with the crest; sin^2 window), so the flat film far from
    // the hump is held at h = 1 and the substrate instability does not grow new waves.
    // crest_every > 0: write t, unwrapped crest position, h_m, h a quarter box behind the crest to crest.csv every
    // crest_every steps. step_log_every: per-step log line every n steps (default 1 = unchanged).
    double init_hump_amp = 0.0;
    double init_hump_width = 5.0;
    double damp_width = 0.0;
    double damp_rate = 1.0;
    int crest_every = 0;
    int step_log_every = 1;

    // Grid
    int N = 0;

    // Physical parameters
    double Re_input = 0.0;
    double theta_deg = 0.0;
    double rho = 0.0;
    double mu = 0.0;
    double Ca_input = 0.0;
};


struct Parameters
{
    InputParameters in;

    // ---------------------------------------------------------
    // Physical constants/scales
    // ---------------------------------------------------------

    double g = 9.81;

    double theta = 0.0;
    double nu = 0.0;

    double hN = 0.0;
    double uN = 0.0;
    double TN = 0.0;

    double Re = 0.0;
    double F2 = 0.0;
    double We = 0.0;
    double Ca = 0.0;
    double gamma = 0.0;

    double fcut_noise = 0.0;

    // ---------------------------------------------------------
    // Canonical NONDIMENSIONAL simulation quantities
    // ---------------------------------------------------------

    double L = 0.0;
    double t_end = 0.0;
    double dt = 0.0;
    double t_save = 0.0;

    // ---------------------------------------------------------
    // Corresponding dimensional values
    // Useful for output/metadata
    // ---------------------------------------------------------

    double Ldim = 0.0;
    double t_end_dim = 0.0;
    double dt_dim = 0.0;
    double t_save_dim = 0.0;

    // ---------------------------------------------------------
    // Numerical parameters
    // ---------------------------------------------------------

    int ng = 1;
    int Nx = 0;

    double dx = 0.0;

    int nsteps = 0;
    int save_every = 1;
    int progress_every = 1;

    double h_floor = 1.0e-7;

    static Parameters from_file(const std::string& filename);
};
