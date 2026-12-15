#include "physics/rhs.hpp"
#include "physics/boundary_conditions.hpp"
#include "physics/capillary.hpp"
#include "physics/source_terms.hpp"
#include "oracle/oracle_forcing.hpp"  // ORACLE
#include "ml/ml_closure.hpp"  // MLCLOSURE
#include "closures/structured_closure.hpp"  // STRUCTCLOSURE

RHS evaluate_rhs(const State& input, double t, const Parameters& p,
                 const ClosureModel& closure, const ChangNoise& noise,
                 FluxDiagnostics* diagnostics) {
    State s=input; // MATLAB solveRHS applies BC to local copies.
    if(p.in.periodic) apply_periodic_bc(s,p.ng);  // PERIODIC
    else apply_white_noise_bc(s,p.ng,noise,t,p.in.q_inlet_scale);  // QINLET
    if(const auto* o=OracleForcing::active()) o->apply_inlet(s,t,p);  // ORACLE

    auto flux=compute_rusanov_fluxes(s,p.ng,p.dx,p,closure,diagnostics);
    RHS rhs(s.size());
    const int nx=static_cast<int>(s.size());
    for(int i=p.ng;i<nx-p.ng;++i){
        rhs.h[i]=-(flux.h[i]-flux.h[i-1])/p.dx;
        rhs.q[i]=-(flux.q[i]-flux.q[i-1])/p.dx;
        rhs.r[i]=-(flux.r[i]-flux.r[i-1])/p.dx;
    }

    const auto cap=compute_augmented_capillary(s,p);
    const auto src=compute_momentum_source(s,p,closure);
    const auto visc=compute_viscous_diffusion(s,p);
    for(int i=p.ng;i<nx-p.ng;++i){
        rhs.q[i]+=src[i]+visc[i]+cap.q[i];
        rhs.r[i]+=cap.r[i];
    }
    if(const auto* o=OracleForcing::active()) o->add_source(rhs.q,t,p);  // ORACLE
    if(const auto* m=MLClosure::active()) m->add_source(rhs.q,s.h,s.q,p);  // MLCLOSURE
    if(const auto* sc=StructuredClosure::active()) sc->add_source(rhs.q,s.h,s.q,p);  // STRUCTCLOSURE
    if(const auto* fm=FlatMLPClosure::active()) fm->add_source(rhs.q,s.h,s.q,p);  // STRUCTCLOSURE
    for(const auto* fm: FlatMLPClosure::extra()) fm->add_source(rhs.q,s.h,s.q,p);  // ENSEMBLE
    // Ghost RHS stays zero by construction.
    return rhs;
}
