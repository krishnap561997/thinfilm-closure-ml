#include "config/parameters.hpp"   // Reads input.txt and computed ND scales/params
#include "core/state.hpp"          // Holds evolving fields h, q and r
#include "core/diagnostics.hpp"    // Checks minimum h, maximum h_x, hyperbolicity
#include "closures/analytical_lavalle.hpp"  // Analytical closure relations
#include "forcing/chang_noise.hpp"
#include "physics/boundary_conditions.hpp"  // INLETFIX          // Chang white noise inlet BC
#include "integrators/rk4.hpp"              // RK4 time stepper
#include "io/hdf5_writer.hpp"               // Output hdf5 files
#include "oracle/oracle_forcing.hpp"         // ORACLE
#include "ml/ml_closure.hpp"                   // MLCLOSURE
#include "closures/structured_closure.hpp"     // STRUCTCLOSURE
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>

int main(int argc,char** argv){      //Arguments let you run either ./thinfilm or ./thinfilm my_input.txt [oracle.txt]
    try{
        const std::string input=(argc>1)?argv[1]:"input.txt"; //Default to input.txt if not my_input.txt not provided

        Parameters p=Parameters::from_file(input);


        std::cout
          << std::scientific
          << std::setprecision(6)
          << "\n--- Physical scales ---\n"
          << "hN          = " << p.hN << " m\n"
          << "uN          = " << p.uN << " m/s\n"
          << "TN          = " << p.TN << " s\n"
          << "\n--- Domain ---\n"
          << "L           = " << p.L << '\n'
          << "Ldim        = " << p.Ldim << " m\n"
          << "N           = " << p.in.N << '\n'
          << "dx          = " << p.dx << '\n'
          << "\n--- Time ---\n"
          << "t_end       = " << p.t_end << '\n'
          << "t_end_dim   = " << p.t_end_dim << " s\n"
          << "dt          = " << p.dt << '\n'
          << "dt_dim      = " << p.dt_dim << " s\n"
          << "nsteps      = " << p.nsteps << '\n'
          << "t_save      = " << p.t_save << '\n'
          << "t_save_dim  = " << p.t_save_dim << " s\n"
          << "\n--- Dimensionless groups ---\n"
          << "Re          = " << p.Re << '\n'
          << "Ca          = " << p.Ca << '\n'
          << "We          = " << p.We << '\n'
          << "F2          = " << p.F2 << '\n'
          << std::endl;

        State state(static_cast<std::size_t>(p.Nx));  //Create a solution state, State ( Fields h,q,r)

        // Initial condition
        std::fill(state.h.begin(),state.h.end(),1.0); std::fill(state.q.begin(),state.q.end(),1.0); 
        std::fill(state.r.begin(),state.r.end(),0.0);
        double t0=0.0;  // start time of the run

        std::unique_ptr<OracleForcing> oracle;  // ORACLE (argv[2] = "none": flat start, Chang inlet; ML via argv[3])
        if(argc>2 && std::string(argv[2])!="none"){ oracle=std::make_unique<OracleForcing>(argv[2],p); OracleForcing::set_active(oracle.get()); oracle->set_initial_state(state,p); t0=oracle->t_begin(); std::cout<<oracle->summary(); }  // ORACLE

        std::unique_ptr<MLClosure> mlc;  // MLCLOSURE
        std::unique_ptr<StructuredClosure> scl;  // STRUCTCLOSURE (argv[3] with a structured_table key)
        std::unique_ptr<FlatMLPClosure> fml;  // STRUCTCLOSURE (argv[3] with a flat_mlp key)
        std::vector<std::unique_ptr<FlatMLPClosure>> fens;  // ENSEMBLE (15 Dec): members, each scaled by 1/N
        if(argc>3 && FlatMLPClosure::is_ensemble(argv[3])){ const auto files=FlatMLPClosure::ensemble_files(argv[3]);
            for(const auto& f: files){ fens.push_back(std::make_unique<FlatMLPClosure>(f,p)); fens.back()->set_scale(1.0/double(files.size())); std::cout<<fens.back()->summary(); }
            FlatMLPClosure::set_active(fens[0].get()); for(std::size_t k=1;k<fens.size();++k) FlatMLPClosure::add_extra(fens[k].get());
            std::cout<<"ENSEMBLE: "<<files.size()<<" members, S averaged"<<std::endl; }
        else if(argc>3 && FlatMLPClosure::is_config(argv[3])){ fml=std::make_unique<FlatMLPClosure>(argv[3],p); FlatMLPClosure::set_active(fml.get()); std::cout<<fml->summary(); }  // STRUCTCLOSURE
        else if(argc>3 && StructuredClosure::is_structured_config(argv[3])){ scl=std::make_unique<StructuredClosure>(argv[3],p); StructuredClosure::set_active(scl.get()); std::cout<<scl->summary(); }  // STRUCTCLOSURE
        else if(argc>3){ mlc=std::make_unique<MLClosure>(argv[3],p); MLClosure::set_active(mlc.get()); std::cout<<mlc->summary(); }  // MLCLOSURE

        // Inlet forcing. noise.value(t) gives forcing value at time t
        ChangNoise noise(p.in.MNOISE,p.fcut_noise,p.in.F0_noise,p.in.noise_seed);  // NOISESEED (default 1)
        if (p.in.noise_seed != 1) std::cout << "NOISESEED: inlet noise seed " << p.in.noise_seed << std::endl;
        if (p.in.periodic) {  // PERIODIC
            if (oracle) throw std::runtime_error("periodic = 1 cannot be combined with an oracle file");
            const double k = 2.0 * M_PI * p.in.init_nwaves / p.L;
            for (int i = 0; i < p.in.N; ++i) {
                const int I = p.ng + i; const double xc = (i + 0.5) * p.dx;
                double h = 1.0 + p.in.init_amp * std::cos(k * xc), hx = -p.in.init_amp * k * std::sin(k * xc);
                if (p.in.init_hump_amp > 0.0) {  // SOLITARY: single Gaussian hump on h = 1
                    const double z = (xc - 0.5 * p.L) / p.in.init_hump_width, g = std::exp(-z * z);
                    h = 1.0 + p.in.init_hump_amp * g; hx = -2.0 * z / p.in.init_hump_width * p.in.init_hump_amp * g;
                }
                if (p.in.init_sub_amp != 0.0) {  // SUBSEED
                    const double k1 = 2.0 * M_PI / p.L;
                    h += p.in.init_sub_amp * std::cos(k1 * xc); hx -= p.in.init_sub_amp * k1 * std::sin(k1 * xc);
                }
                state.h[I] = h; state.q[I] = h * h * h; state.r[I] = std::sqrt(h / p.We) * hx;
            }
            apply_periodic_bc(state, p.ng);
            if (p.in.init_hump_amp > 0.0 || p.in.damp_width > 0.0 || p.in.crest_every > 0)  // SOLITARY
                std::cout << "SOLITARY: hump amp " << p.in.init_hump_amp << " width " << p.in.init_hump_width
                          << ", damp width " << p.in.damp_width << " rate " << p.in.damp_rate
                          << ", crest_every " << p.in.crest_every << std::endl;
            std::cout << "PERIODIC: L " << p.L << ", N " << p.in.N << ", ng " << p.ng << ", k " << k
                      << ", init_amp " << p.in.init_amp << ", nwaves " << p.in.init_nwaves
                      << (p.in.init_sub_amp != 0.0 ? ", init_sub_amp " + std::to_string(p.in.init_sub_amp) : std::string()) << std::endl;
        }
        if (p.in.q_inlet_scale != 1.0) std::cout << "QINLET: inlet flux scale " << p.in.q_inlet_scale << " (h_in = " << std::cbrt(p.in.q_inlet_scale) << ")" << std::endl;  // QINLET

        // Analytical Closure terms. We can change it to ML closure terms later. 
        AnalyticalLavalleClosure lavalle_closure;
        const ClosureModel& closure = scl ? static_cast<const ClosureModel&>(*scl) : lavalle_closure;  // STRUCTCLOSURE


        // Create physical grid coordinates. Change it to a SEM mesh when NekRS
        Field x(static_cast<std::size_t>(p.in.N));
        for(int i=0;i<p.in.N;++i) x[i]=(i+0.5)*p.dx; //Cell-centered coordinates

        // Output writers - State variables, inlet signal
        H5TrainingWriter writer("thinfilm_training_data.h5",x,p);
        std::ofstream inlet("inlet_signal.csv"); inlet<<"t_nd,t_dim,F,q_inlet\n";

        // Start run-time solver. chrono cpp equivalent of tic toc
        auto start=std::chrono::steady_clock::now();
        // CRASHDUMP: keep the last CRASH_N states (every CRASH_EVERY steps) and, if a step throws, write them
        // and the last good state to crash_states.h5 (same layout as thinfilm_training_data.h5; dh/dt, dq/dt zero).
        const int CRASH_EVERY=std::max(1,static_cast<int>(std::lround(0.1/p.dt))), CRASH_N=200;
        std::vector<std::pair<double,State>> ring; ring.reserve(CRASH_N);
        int ring_next=0;
        State last=state; double t_last=t0;
        auto dump_crash=[&](){
            H5TrainingWriter cw("crash_states.h5",x,p);
            Field h(p.in.N),q(p.in.N),r(p.in.N),z(p.in.N,0.0);
            auto put=[&](double tt,const State& s){
                for(int i=0;i<p.in.N;++i){const int I=p.ng+i; h[i]=s.h[I]; q[i]=s.q[I]; r[i]=s.r[I];}
                const double F=noise.value(tt); cw.append(tt,h,q,r,z,z,F,1.0+F);
            };
            const int nr=static_cast<int>(ring.size());
            for(int k=0;k<nr;++k){ const auto& e=ring[(ring_next+k)%nr]; if(e.first<t_last) put(e.first,e.second); }
            put(t_last,last);
            std::cerr<<"crash_states.h5: "<<nr<<" states every "<<CRASH_EVERY*p.dt<<" + last good state t="<<t_last<<'\n';
        };
        try{
        for(int n=0;n<p.nsteps;++n){
            const double t=t0+n*p.dt;
            last=state; t_last=t;
            if(n%CRASH_EVERY==0){
                if(static_cast<int>(ring.size())<CRASH_N) ring.emplace_back(t,state);
                else ring[ring_next]={t,state};
                ring_next=(ring_next+1)%CRASH_N;
            }
            const State& old=last;
            const double F0=noise.value(t);
            if(!oracle || t+p.dt>=oracle->save_from()-1e-9) inlet<<std::setprecision(17)<<t<<','<<t*p.TN<<','<<F0<<','<<p.in.q_inlet_scale*(1.0+F0)<<'\n';  // QINLET

            const auto step_start=std::chrono::steady_clock::now();
            rk4_step(state,t,p.dt,p,closure,noise);  //RK4 step has the numerical pipeline
            // INLETFIX: the BC clamps the first physical cell (and ghosts) only in the RHS copy, so
            // the stored cell was integrated with an RHS that is never used and drifted in the
            // output. Re-impose the inlet state on the stored state; the dynamics are unchanged.
            if(p.in.periodic && (p.in.damp_width>0.0 || p.in.crest_every>0)){  // SOLITARY
                int ic=0; for(int i=1;i<p.in.N;++i) if(state.h[p.ng+i]>state.h[p.ng+ic]) ic=i;
                const double hm1=state.h[p.ng+(ic-1+p.in.N)%p.in.N], h0=state.h[p.ng+ic], hp1=state.h[p.ng+(ic+1)%p.in.N];
                const double den=hm1-2.0*h0+hp1, off=(den!=0.0)?0.5*(hm1-hp1)/den:0.0;
                const double xc=(ic+0.5+off)*p.dx, hm=h0-0.25*(hm1-hp1)*off;
                if(p.in.damp_width>0.0){
                    const double fac=1.0-std::exp(-p.in.damp_rate*p.dt);
                    for(int i=0;i<p.in.N;++i){
                        double d=std::fmod((i+0.5)*p.dx-(xc+0.5*p.L),p.L); if(d<-0.5*p.L) d+=p.L; if(d>0.5*p.L) d-=p.L;
                        if(std::fabs(d)>=0.5*p.in.damp_width) continue;
                        const double cw=std::cos(M_PI*d/p.in.damp_width), wgt=fac*cw*cw;
                        const int I=p.ng+i;
                        state.h[I]+=wgt*(1.0-state.h[I]); state.q[I]+=wgt*(1.0-state.q[I]); state.r[I]-=wgt*state.r[I];
                    }
                }
                if(p.in.crest_every>0 && (n+1)%p.in.crest_every==0){
                    static std::ofstream crest("crest.csv"); static double xprev=-1.0, xun=0.0;
                    if(xprev<0.0){ crest<<"t,x_crest,h_m,h_behind,dev_ahead,h_mean\n"; xun=xc; }
                    else { double dxc=xc-xprev; if(dxc<-0.5*p.L) dxc+=p.L; if(dxc>0.5*p.L) dxc-=p.L; xun+=dxc; }
                    xprev=xc;
                    int ib=static_cast<int>(std::floor((xc-0.25*p.L)/p.dx)); ib=((ib%p.in.N)+p.in.N)%p.in.N;
                    // dev_ahead: max |h - 1| from 0.05 L to 0.2 L ahead of the crest (flat film ahead); h_mean: box mean
                    double dev=0.0, hs=0.0;
                    const int ia=static_cast<int>(std::floor((xc+0.05*p.L)/p.dx)), na=static_cast<int>(0.15*p.L/p.dx);
                    for(int k=0;k<na;++k){ const int j=(((ia+k)%p.in.N)+p.in.N)%p.in.N; dev=std::max(dev,std::fabs(state.h[p.ng+j]-1.0)); }
                    for(int i=0;i<p.in.N;++i) hs+=state.h[p.ng+i];
                    crest<<std::setprecision(12)<<t+p.dt<<','<<xun<<','<<hm<<','<<state.h[p.ng+ib]<<','<<dev<<','<<hs/p.in.N<<'\n';
                    if(((n+1)/p.in.crest_every)%100==0) crest.flush();
                }
            }
            if(p.in.periodic) apply_periodic_bc(state,p.ng);  // PERIODIC
            else apply_white_noise_bc(state,p.ng,noise,t+p.dt,p.in.q_inlet_scale);  // QINLET
            if(oracle) oracle->apply_inlet(state,t+p.dt,p);  // ORACLE
            // NANSTOP (3 Dec 2026): stop at the first non-finite h or q (otherwise the run keeps stepping on NaN
            // and exits 0). Throwing writes crash_states.h5 (last good state t_last) and returns 1.
            for(int i=0;i<p.in.N;++i){
                const int I=p.ng+i;
                if(!std::isfinite(state.h[I]) || !std::isfinite(state.q[I])){
                    std::ostringstream m; m<<"non-finite state at t="<<std::setprecision(10)<<t+p.dt
                                           <<" x="<<(i+0.5)*p.dx<<" (h="<<state.h[I]<<", q="<<state.q[I]<<")";
                    throw std::runtime_error(m.str());
                }
            }
            // BC -> MUSCL recon -> closure -> Rusanov flux -> flux div -> source + viscous +
            // capillary

            // Per-step log line (Basilisk style), flushed so run.log is live:
            // step index, nondimensional t, dt, wall time of this step and in total, cells*steps/s
            if((n+1)%p.in.step_log_every==0 || n==0){  // SOLITARY: step_log_every
                const auto now=std::chrono::steady_clock::now();
                const double wall=std::chrono::duration<double>(now-start).count();
                const double wstep=std::chrono::duration<double>(now-step_start).count();
                const auto flags=std::cout.flags(); const auto prec=std::cout.precision();
                std::cout<<std::defaultfloat<<"i "<<(n+1)<<" t "<<std::setprecision(10)<<t+p.dt
                         <<std::setprecision(4)<<" dt "<<p.dt<<" step "<<wstep<<" s wall "<<wall
                         <<" s speed "<<double(p.in.N)*(n+1)/std::max(wall,1e-12)<<" cells.step/s"<<std::endl;
                std::cout.flags(flags); std::cout.precision(prec);
            }

            // Checks diagnostics every progress_every timesteps
            if((n+1)%p.progress_every==0 || n==0){
                const auto d=compute_diagnostics(state,p,closure);
                std::cout<<"step "<<(n+1)<<" / "<<p.nsteps<<"; t="<<(t+p.dt)*p.TN<<" s"
                         <<"; h_min="<<d.h_min<<"; |hx|_max="<<d.max_abs_hx
                         <<"; min(discriminant)="<<d.min_hyperbolic_discriminant<<std::endl;
            }

            // Saves h5 files every save_every timesteps
            if((n+1)%p.save_every==0 && (!oracle || t+p.dt>=oracle->save_from()-1e-9)){  // ORACLE save_from
                Field h(p.in.N),q(p.in.N),r(p.in.N),dhdt(p.in.N),dqdt(p.in.N);
                for(int i=0;i<p.in.N;++i){
                    const int I=p.ng+i;
                    h[i]=state.h[I]; q[i]=state.q[I]; r[i]=state.r[I];
                    dhdt[i]=(state.h[I]-old.h[I])/p.dt; dqdt[i]=(state.q[I]-old.q[I])/p.dt;
                }
                const double state_time=t+p.dt; 
                const double F=noise.value(state_time);
                writer.append(state_time,h,q,r,dhdt,dqdt,F,1.0+F);
            }
        }
        }catch(const std::exception&){ try{ dump_crash(); }catch(...){ std::cerr<<"crash dump failed\n"; } throw; }

        
        Field hf(p.in.N),qf(p.in.N),rf(p.in.N);
        for(int i=0;i<p.in.N;++i){hf[i]=state.h[p.ng+i];qf[i]=state.q[p.ng+i];rf[i]=state.r[p.ng+i];}
        std::ofstream final("final_state.csv"); final<<"x_dim,h,u_dim,w\n";
        for(int i=0;i<p.in.N;++i) final<<std::setprecision(17)<<x[i]*p.hN<<','<<hf[i]<<','<<p.uN*qf[i]/hf[i]<<','<<rf[i]/hf[i]<<'\n';

        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"Completed in "<<elapsed<<" s\n"
                 <<"# "<<p.nsteps<<" steps, "<<elapsed<<" s real, "<<p.in.N<<" cells, "
                 <<double(p.in.N)*p.nsteps/std::max(elapsed,1e-12)<<" cells.step/s, "
                 <<elapsed/std::max(p.nsteps,1)<<" s/step"<<std::endl;
    }catch(const std::exception& e){ std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1; }
    return 0;
}
