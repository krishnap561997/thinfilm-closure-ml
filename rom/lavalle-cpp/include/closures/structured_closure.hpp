#pragma once
// Structured closure V1 (docs/plans/structured-closure-os-plan.md sec. 3.2, tasks C.4-C.9).  // STRUCTCLOSURE
//   d_t q + d_x[ Phi(h) q^2/h + P_Lav(h) + dP(h) ] = kappa(h) (Q - q)/h^2 + capillary + viscous
//   Q = h^3 (1 + g1(h) h_x + g2(h) q_x + g3(h) h_xx),  gradients D_G(sigma) (Gaussian, as in training)
// Flux part: through ClosurePoint (phi_sf, dphi_sf_dh, dP, ddP_dh) into the Rusanov flux and its
// wave speed.  Relaxation part: Lavalle's tau_w stays in compute_momentum_source and add_source adds
//   [kappa (Q - q) - (3/Re)(h^3 - q)] / h^2.
// Coefficients are 1D tables in h for the run's (Re, Ca, beta), exported by
// ml/structured_closure/export_tables.py (columns h Phi Phi_h dP dP_h kappa g1 g2 g3, uniform h).
// Run: ./thinfilm input.txt <oracle.txt|none> sc.txt   with sc.txt keys
//   structured_table = <file>      required (its presence selects this closure instead of MLClosure)
//   sigma = 0.5                    gradient filter width [h_N]; must match training (checked against table header)
//   relax = 1                      0: flux part only (diagnostic)
#include "closures/closure_model.hpp"
#include "core/fields.hpp"
#include <memory>
#include <string>
#include <vector>

class StructuredClosure : public ClosureModel {
public:
    StructuredClosure(const std::string& config_file, const Parameters& p);
    ClosurePoint evaluate(double h, double q, const Parameters& p) const override;
    void add_source(Field& rhs_q, const Field& h, const Field& q, const Parameters& p) const;
    std::string summary() const { return desc_; }
    static bool is_structured_config(const std::string& file);
    static const StructuredClosure* active() { return active_; }
    static void set_active(const StructuredClosure* s) { active_ = s; }
private:
    enum Col { PHI = 0, PHI_H, DP, DP_H, KAP, G1, G2, G3, NCOL };
    double lookup(Col c, double h) const;
    std::vector<double> tab_[NCOL];
    double h0_ = 0, dh_ = 1, sigma_ = 0.5;
    int n_ = 0;
    bool relax_ = true;
    std::string desc_;
    static inline const StructuredClosure* active_ = nullptr;
};

// Flat-film-exact source MLP (progress tracker "Next options", option 2).  // STRUCTCLOSURE
//   S = N(h, q, h_x, q_x, h_xx, Re, Ca, angle) - N(h, h^3, 0, 0, 0, Re, Ca, angle), added to the q-equation as -S.
// Gradients: zero-sum D_G(sigma) (gauss_deriv_hN), as in training.  The flux stays Lavalle's.
// Config (third argument): flat_mlp = <file in MLP format>, sigma = <h_N>.  Export: ml/structured_closure/export_mlp.py
// Neighbourhood inputs (12 Dec 2026, train.py --nbr; docs/plans/nbr-inputs-rom-plan.md), by input name:
//   h_x_s<t>, q_x_s<t>, h_xx_s<t>   zero-sum D_G(sigma2) derivatives, config key sigma2 = <h_N>
//   h_m<a>, h_p<a>, q_m<a>, q_p<a>  h, q at x -+ a (h_N), linear interpolation between cells; where x + a leaves the
//                                   interior the index is clamped to the first / last interior cell
// The flat reference sets offset h to the local h and offset q to h^3 (so N0 stays a function of the local h).
//   q_xx                            zero-sum D_G(sigma) second derivative of q at the local sigma (QXX, 12 Dec 2026)
// Safeguard: clip_<name> for the sigma2 derivatives and q_xx; offset h, q are clamped with clip_h, clip_dq.
class MLP;
class FlatMLPClosure {
public:
    FlatMLPClosure(const std::string& config_file, const Parameters& p);
    ~FlatMLPClosure();
    void add_source(Field& rhs_q, const Field& h, const Field& q, const Parameters& p) const;
    std::string summary() const { return desc_; }
    static bool is_config(const std::string& file);
    static const FlatMLPClosure* active() { return active_; }
    static void set_active(const FlatMLPClosure* s) { active_ = s; }
    // Ensemble (ENSEMBLE, 15 Dec): a config with "ensemble = cfg1 cfg2 ..." (no flat_mlp key) builds one member per
    // file, each scaled by 1/N, so the ROM adds mean_k S_k (each member keeps its own safeguard weight). Members after
    // the first are applied through extra(); a single closure leaves extra() empty and scale_ = 1 (bit-identical).
    static bool is_ensemble(const std::string& file);
    static std::vector<std::string> ensemble_files(const std::string& file);
    void set_scale(double s) { scale_ = s; }
    static const std::vector<const FlatMLPClosure*>& extra() { return extra_; }
    static void add_extra(const FlatMLPClosure* s) { extra_.push_back(s); }
private:
    std::unique_ptr<MLP> mlp_;
    double sigma_ = 0.5;
    bool flat_ = true;   // flat_subtract = 0 (ablation, 12 Dec): S = N(...) without the flat-film reference N0
    bool fast_ = false;  // fast_mlp = 1 (FASTMLP, 14 Dec): MLP::eval_block (single precision, blocks); default off = old path bit for bit
    std::string desc_;
    // N0(h) = N(h, h^3, 0, 0, 0; p) tabulated once per run (p is fixed), linear interpolation; h = 1 is a node,
    // so the uniform film stays exact. Outside [t0_, t0_ + (nt_-1) dt_] the network is evaluated directly.
    std::vector<double> n0_; double t0_ = 0, tdh_ = 1e-4; int nt_ = 0;
    // Safeguard (off unless the config has the keys; 19 Nov): clip_<v> = lo hi clamps the network inputs to the
    // training range, v in h, dq (= q - h^3), h_x, q_x, h_xx; the clamped state is (hc, hc^3 + clamp(q - h^3), ...)
    // so a flat film stays exact. taper_h = h0 h1 multiplies S by a smoothstep in h, 0 below h0 and 1 above h1.
    enum { CH = 0, CDQ, CHX, CQX, CHXX, NCLIP };
    double clo_[NCLIP], chi_[NCLIP]; bool clip_[NCLIP] = {false, false, false, false, false};
    double taper0_ = 0, taper1_ = 0; bool taper_ = false;
    // In-distribution fade (9 Dec, `_sg2`): env_h = nodes, env_qlo / env_qhi = training envelope of q at the nodes
    // (linear interpolation, constant beyond the ends), env_dq = fade width in q: S is multiplied by
    // smoothstep(1 - d/env_dq), d = distance of q outside [qlo(h), qhi(h)]. fade_h = h1 h2: weight 1 below h1, 0 above
    // h2. Cells outside the data fall back to Lavalle instead of being clamped to the edge of the data.
    std::vector<double> env_h_, env_qlo_, env_qhi_; double env_dq_ = 0.5; bool env_ = false;
    double fadeh1_ = 0, fadeh2_ = 0; bool fadeh_ = false;
    double env_weight(double h, double q) const;
    double n0_of(double h, const Parameters& p) const;
    // Neighbourhood inputs (empty: the 8 local inputs only).
    enum ExKind { EX_HX2, EX_QX2, EX_HXX2, EX_H, EX_Q, EX_QXX };  // EX_QXX: q_xx at the local sigma (QXX, 12 Dec)
    struct Extra { std::string name; ExKind kind; double off; bool clip; double lo, hi; int pair; };  // pair: EX_Q -> its EX_H
    std::vector<Extra> ex_; double sigma2_ = 0.0;
    std::vector<Field> extra_fields(const Field& h, const Field& q, const Parameters& p) const;
    // Flat-reference role of an input: EX_H (local or offset h -> h), EX_Q (q -> h^3), anything else -> 0 or parameter.
    ExKind flat_kind(const std::string& n) const;
    static inline const FlatMLPClosure* active_ = nullptr;
    static inline std::vector<const FlatMLPClosure*> extra_;
    double scale_ = 1.0;
    // LINQXX (19 Dec 2026): S += lin_e_ q_xx, lin_e_ = sum_j c_j phi_j(Re, Ca, theta) from key lin_qxx_poly (10 coefficients,
    // quadratic in p = (ln(Re/60), ln(Ca/0.01)/1.5, (theta - 0.8)/0.6), model.FlatExactMLP.phi); q_xx is the input column kqxx_.
    bool linq_ = false; double lin_e_ = 0.0; int kqxx_ = -1;
};
