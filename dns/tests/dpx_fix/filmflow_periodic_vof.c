/* dpx-fix variant B for the periodic boxes (docs/plans/dpx-dns-fix-plan.md, Stage 2): plain VOF (two-phase.h)
 * with balanced-force surface tension and height-function curvature (tension.h) in place of CLS-VOF
 * (two-phase-clsvof.h) + integral.h. f is initialised directly from h_init (CLS-VOF derived it from d = h - y,
 * the same geometry). No d field. Otherwise identical to dns/periodic/filmflow_periodic.c.
 */
/*
 * filmflow_periodic.c -- falling film in a periodic box (controlled validation runs, Paper 1).
 *
 * Same physics, scaling and solver as dns/oracle/filmflow0_mono.c (two-phase CLSVOF,
 * Nusselt scaling: h_N = 1, mean velocity u_N = 1, gravity G = (3/Re, -3/(Re tan b))),
 * but periodic in x instead of an inlet/outlet. The film starts from a Nusselt film
 * with one Fourier mode on the interface,
 *     h(x, 0) = 1 + AMP cos(2 pi NWAVES x / LX),   u(x, y, 0) = 1.5 (2 h y - y^2) in the liquid,
 * and is run to a saturated travelling wave. The mean thickness is conserved exactly.
 *
 * Box: LX = NWAVES * 2 pi / K (K = target wavenumber in units of 1/h_N), height LX/AR with
 * AR = round(LX / HBOX) blocks of 2^LEVEL_BLOCK x 2^LEVEL_BLOCK cells (multigrid with
 * dimensions(nx = AR)). Production level-14 runs have HBOX = 6.25 and 128 cells per h_box
 * (dx = 0.0488 h_N); LEVEL_BLOCK = 7 keeps that block size.
 *
 * Output: 1D column profiles (column_profiles.h) every T_PROF, 2D snapshots every T_OUT,
 * dumps every T_DUMP. Restarts from ./dump if present.
 */
#include "grid/multigrid.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"
#include "curvature.h"
#include "navier-stokes/conserving.h"

#include "hdf5_headers/output_xdmf_params.h"
#include "column_profiles.h"

double t_out = 50, t_dump = 50, t_end = 400, t_prof = 0.1;
double RE = 120.0, CA = 0.01;
double RHO_L = 1072, RHO_G = 1.225, MU_L = 0.00673, MU_G = 1.7894e-05;
double grav = 9.81;
double angle = 45.*pi/180.;

double K_TARGET = 0.3;   // wavenumber of the box, in 1/h_N
int NWAVES = 1;          // wavelengths per box (perturbed mode number)
double HBOX = 6.25;      // target box height, in h_N
int LEVEL_BLOCK = 7;     // cells per block side = 2^LEVEL_BLOCK
double AMP = 0.01;       // initial interface amplitude, in h_N

double G[2];
double LX;
int AR;
double H0, U0, T0;

scalar f0[];
scalar f_minus[], p_minus[];
vector u_minus[];
double t_minus = 0.;

u.n[bottom] = dirichlet(0);
u.t[bottom] = dirichlet(0);
f[bottom] = dirichlet(1);

void read_params (const char * fname);

static double h_init (double x)
{
  return 1. + AMP*cos(2.*pi*NWAVES*x/LX);
}

int main (int argc, char * argv[])
{
  const char * fname = argc > 1 ? argv[1] : "params.in";

  TOLERANCE = 1e-4;
  NITERMIN = 2;
  NITERMAX = 100;
  CFL = 0.1;

  read_params (fname);

  H0 = cbrt(3.*RE*MU_L*MU_L/(RHO_L*RHO_L*grav*sin(angle)));
  U0 = grav*sin(angle)*H0*H0*RHO_L/MU_L/3.0;
  T0 = H0/U0;

  LX = NWAVES*2.*pi/K_TARGET;
  AR = (int) lround(LX/HBOX);
  if (AR < 1) AR = 1;

  size (LX);
  dimensions (nx = AR, ny = 1);
  periodic (right);
  init_grid (AR << LEVEL_BLOCK);
  X0 = 0;
  Y0 = 0;

  rho1 = 1., rho2 = RHO_G/RHO_L;
  mu1 = 1./RE, mu2 = MU_G/MU_L/RE;
  f.sigma = 1./(RE*CA);

  G[0] = 3./RE;
  G[1] = -(3./RE)/tan(angle);

  system ("mkdir -p output infc profiles");

  fprintf (stderr, "PERIODIC BOX\n");
  fprintf (stderr, "Re: %g  Ca: %g  theta: %g\n", RE, CA, angle*180./pi);
  fprintf (stderr, "K: %.8f  NWAVES: %d  lambda: %.8f\n", K_TARGET, NWAVES, LX/NWAVES);
  fprintf (stderr, "LX: %.8f  AR: %d  height: %.8f  cells: %d x %d  dx: %.6f\n",
           LX, AR, LX/AR, AR << LEVEL_BLOCK, 1 << LEVEL_BLOCK, LX/(AR << LEVEL_BLOCK));
  fprintf (stderr, "AMP: %g  H0 [m]: %.8e  U0 [m/s]: %.8e  T0 [s]: %.8e\n", AMP, H0, U0, T0);
  fprintf (stderr, "T_END: %g  T_OUT: %g  T_DUMP: %g  T_PROF: %g  CFL: %g\n",
           t_end, t_out, t_dump, t_prof, CFL);

  run();
}

void read_params (const char * fname)
{
  FILE * fp;
  if ((fp = fopen (fname, "rt"))) {
    char line[200], key[80], val[80];
    while (fgets (line, 200, fp)) {
      if (sscanf (line, "%79s = %79s", key, val) != 2) continue;
      if      (!strcmp (key, "RE"))          RE = atof (val);
      else if (!strcmp (key, "CA"))          CA = atof (val);
      else if (!strcmp (key, "ANGLE_DEG"))   angle = atof (val)*pi/180.;
      else if (!strcmp (key, "RHO_L"))       RHO_L = atof (val);
      else if (!strcmp (key, "MU_L"))        MU_L = atof (val);
      else if (!strcmp (key, "K"))           K_TARGET = atof (val);
      else if (!strcmp (key, "NWAVES"))      NWAVES = atoi (val);
      else if (!strcmp (key, "HBOX"))        HBOX = atof (val);
      else if (!strcmp (key, "LEVEL_BLOCK")) LEVEL_BLOCK = atoi (val);
      else if (!strcmp (key, "AMP"))         AMP = atof (val);
      else if (!strcmp (key, "CFL"))         CFL = atof (val);
      else if (!strcmp (key, "DT"))          DT = atof (val);
      else if (!strcmp (key, "TOLERANCE"))   TOLERANCE = atof (val);
      else if (!strcmp (key, "T_OUT"))       t_out = atof (val);
      else if (!strcmp (key, "T_DUMP"))      t_dump = atof (val);
      else if (!strcmp (key, "T_PROF"))      t_prof = atof (val);
      else if (!strcmp (key, "T_END"))       t_end = atof (val);
    }
    fclose (fp);
  }
  else
    fprintf (stderr, "file %s not found, using defaults\n", fname);
}

event init (t = 0)
{
  if (!restore (file = "dump")) {
    fraction (f0, h_init(x) - y);
    fraction (f, h_init(x) - y);
    // u.x = cell average of the local Nusselt profile over the liquid part, so that
    // sum_j f u dy gives q = h^3 on the grid (centre sampling gives ~1.6 % less)
    foreach() {
      double h = h_init(x);
      double yb = y - Delta/2., yt = min(y + Delta/2., h);
      double I = 0.;
      if (yt > yb)
        I = 1.5*((h*yt*yt - yt*yt*yt/3.) - (h*yb*yb - yb*yb*yb/3.));
      u.x[] = f0[] > 1e-6 ? I/(f0[]*Delta) : 0.;
      u.y[] = 0.;
    }
    boundary ({f, u});
  }
}

event acceleration (i++)
{
  face vector av = a;
  foreach_face(x) av.x[] += G[0];
  foreach_face(y) av.y[] += G[1];
}

event logfile (i += 10)
{
  if (i == 0)
    fprintf (stderr, "t dt mgp.i mgu.i perf.t perf.speed\n");
  fprintf (stderr, "%g %g %d %d %g %g\n", t, dt, mgp.i, mgu.i, perf.t, perf.speed);
}

event finalize (t += t_dump; t <= t_end)
{
  char name[80];
  sprintf (name, "dump-%06.0f", t);
  p.nodump = false;
  dump (file = name);
  dump (file = "dump");
}

event output_h5 (t += t_out; t <= t_end)
{
  char fname[256];
  sprintf (fname, "output/snapshot_%06.0f", t);
  output_xmf ((scalar *){f, p, f_minus, p_minus}, (vector *){u, u_minus}, fname);
  const char * names[] = {"Re", "Ca", "h0", "u0", "t0", "rho_ratio", "mu_ratio", "angle",
                          "k", "nwaves", "lx", "time", "time_minus", "dt"};
  double values[] = {RE, CA, H0, U0, T0, RHO_G/RHO_L, MU_G/MU_L, angle,
                     K_TARGET, NWAVES, LX, t, t_minus, dt};
  if (append_xmf_parameters (fname, names, values, sizeof(values)/sizeof(values[0])) < 0
      && pid() == 0)
    fprintf (stderr, "Could not append parameters to %s.h5\n", fname);
}

event output_profiles (t += t_prof; t <= t_end)
{
  char fname[256];
  sprintf (fname, "profiles/profile_%011.5f.h5", t);
  const char * names[] = {"Re", "Ca", "h0", "u0", "t0", "rho_ratio", "mu_ratio", "angle",
                          "k", "nwaves", "lx", "amp", "time", "time_minus", "dt"};
  double values[] = {RE, CA, H0, U0, T0, RHO_G/RHO_L, MU_G/MU_L, angle,
                     K_TARGET, NWAVES, LX, AMP, t, t_minus, dt};
  if (output_column_profiles (fname, f, u, p, f_minus, u_minus, p_minus,
                              names, values, sizeof(values)/sizeof(values[0])) < 0)
    fprintf (stderr, "Could not write %s\n", fname);
}

// after the output events, so the *_minus fields hold the previous step when written
event save_previous (i++)
{
  t_minus = t;
  foreach() {
    f_minus[] = f[];
    p_minus[] = p[];
    foreach_dimension()
      u_minus.x[] = u.x[];
  }
}
