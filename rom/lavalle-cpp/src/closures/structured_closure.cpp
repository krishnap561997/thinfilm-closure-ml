#include "closures/structured_closure.hpp"  // STRUCTCLOSURE
#include "ml/ml_closure.hpp"                // gauss_deriv_hN
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {
std::map<std::string, std::string> read_kv(const std::string& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("StructuredClosure: cannot open " + file);
    std::map<std::string, std::string> kv; std::string line;
    while (std::getline(in, line)) {
        const auto hash = line.find('#'); if (hash != std::string::npos) line = line.substr(0, hash);
        const auto eq = line.find('='); if (eq == std::string::npos) continue;
        auto trim = [](std::string s) { s.erase(0, s.find_first_not_of(" \t")); s.erase(s.find_last_not_of(" \t\r") + 1); return s; };
        kv[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
    }
    return kv;
}
}

bool StructuredClosure::is_structured_config(const std::string& file) {
    try { return read_kv(file).count("structured_table") > 0; } catch (...) { return false; }
}

StructuredClosure::StructuredClosure(const std::string& config_file, const Parameters& p) {
    auto kv = read_kv(config_file);
    const std::string tf = kv.at("structured_table");
    if (kv.count("sigma")) sigma_ = std::stod(kv["sigma"]);
    if (kv.count("relax")) relax_ = std::stoi(kv["relax"]) != 0;
    std::ifstream in(tf);
    if (!in) throw std::runtime_error("StructuredClosure: cannot open table " + tf);
    std::string line; std::vector<double> hs; double tsig = -1, tRe = -1;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            std::istringstream ss(line.substr(1)); std::string key; ss >> key;
            if (key == "sigma") ss >> tsig;
            if (key == "Re") ss >> tRe;
            continue;
        }
        std::istringstream ss(line); double h; ss >> h; hs.push_back(h);
        for (int c = 0; c < NCOL; ++c) { double v; ss >> v; tab_[c].push_back(v); }
    }
    n_ = int(hs.size());
    if (n_ < 2) throw std::runtime_error("StructuredClosure: empty table " + tf);
    h0_ = hs[0]; dh_ = (hs.back() - hs[0]) / (n_ - 1);
    if (tsig > 0 && std::abs(tsig - sigma_) > 1e-9)
        throw std::runtime_error("StructuredClosure: sigma in " + config_file + " differs from the table's");
    if (tRe > 0 && std::abs(tRe - p.Re) > 1e-6 * p.Re)
        throw std::runtime_error("StructuredClosure: table exported for another Re");
    // stiffness monitor (C.9): max kappa dt / h^2 over h in [0.2, 4]
    double stiff = 0;
    for (double h = 0.2; h <= 4.0; h += 0.01) stiff = std::max(stiff, lookup(KAP, h) * p.dt / (h * h));
    std::ostringstream d;
    d << "Structured closure V1: table " << tf << " (" << n_ << " points, h " << h0_ << "-" << hs.back()
      << "), sigma " << sigma_ << (relax_ ? "" : ", relaxation OFF") << "; max kappa dt/h^2 (h 0.2-4) = " << stiff
      << (stiff > 0.5 ? "  WARNING: > 0.5, consider implicit relaxation (C.9)" : "") << "\n";
    desc_ = d.str();
}

double StructuredClosure::lookup(Col c, double h) const {
    const double s = std::clamp((h - h0_) / dh_, 0.0, double(n_ - 1) - 1e-12);
    const int i = int(s); const double w = s - i;
    return (1 - w) * tab_[c][i] + w * tab_[c][i + 1];
}

ClosurePoint StructuredClosure::evaluate(double h, double q, const Parameters&) const {
    ClosurePoint c;
    c.phi_sf = lookup(PHI, h);
    c.dphi_sf_dh = lookup(PHI_H, h);
    c.dphi_sf_dq = 0.0;
    c.dP = lookup(DP, h);
    c.ddP_dh = lookup(DP_H, h);
    c.tau_w = 3.0 * q / (h * h);   // Lavalle; the relaxation correction is added in add_source
    return c;
}

void StructuredClosure::add_source(Field& rhs_q, const Field& h, const Field& q, const Parameters& p) const {
    if (!relax_) return;
    const Field hx = gauss_deriv_hN(h, sigma_, p.dx, 1), qx = gauss_deriv_hN(q, sigma_, p.dx, 1),
                hxx = gauss_deriv_hN(h, sigma_, p.dx, 2);
    const int nx = int(h.size());
    for (int i = p.ng; i < nx - p.ng; ++i) {
        const double hh = std::max(h[i], 1e-12), h3 = hh * hh * hh;
        const double Q = h3 * (1.0 + lookup(G1, hh) * hx[i] + lookup(G2, hh) * qx[i] + lookup(G3, hh) * hxx[i]);
        rhs_q[i] += (lookup(KAP, hh) * (Q - q[i]) - 3.0 / p.Re * (h3 - q[i])) / (hh * hh);
    }
}

// ------------------------------------------------------------------------------------------------ FlatMLPClosure
bool FlatMLPClosure::is_config(const std::string& file) {
    try { return read_kv(file).count("flat_mlp") > 0; } catch (...) { return false; }
}

bool FlatMLPClosure::is_ensemble(const std::string& file) {
    try { return read_kv(file).count("ensemble") > 0; } catch (...) { return false; }
}

std::vector<std::string> FlatMLPClosure::ensemble_files(const std::string& file) {
    std::istringstream ss(read_kv(file).at("ensemble")); std::vector<std::string> v; std::string t;
    while (ss >> t) v.push_back(t);
    if (v.empty()) throw std::runtime_error("FlatMLPClosure: empty ensemble in " + file);
    return v;
}

FlatMLPClosure::FlatMLPClosure(const std::string& config_file, const Parameters& p) {
    auto kv = read_kv(config_file);
    mlp_ = std::make_unique<MLP>(kv.at("flat_mlp"));
    if (kv.count("sigma")) sigma_ = std::stod(kv["sigma"]);
    if (kv.count("sigma2")) sigma2_ = std::stod(kv["sigma2"]);
    if (kv.count("flat_subtract")) flat_ = std::stoi(kv["flat_subtract"]) != 0;  // FLATSUB (ablation)
    if (kv.count("fast_mlp")) fast_ = std::stoi(kv["fast_mlp"]) != 0;            // FASTMLP (14 Dec 2026)
    if (fast_ && !mlp_->fast_ok()) throw std::runtime_error("FlatMLPClosure: fast_mlp = 1 but a layer is wider than MLP::MAXW");
    auto num = [](std::string t) { std::replace(t.begin(), t.end(), 'p', '.'); std::size_t k = 0;
                                   const double v = std::stod(t, &k); if (k != t.size()) throw std::invalid_argument(t); return v; };
    for (const auto& n : mlp_->inputs()) {
        if (n == "h" || n == "q" || n == "h_x" || n == "q_x" || n == "h_xx" || n == "Re" || n == "Ca" || n == "angle") continue;
        Extra e{n, EX_H, 0.0, false, 0.0, 0.0, -1};
        bool ok = false;
        if (n == "q_xx") { e.kind = EX_QXX; ex_.push_back(e); continue; }  // QXX
        try {
            for (const auto& [pre, kind] : {std::pair<std::string, ExKind>{"h_xx_s", EX_HXX2}, {"h_x_s", EX_HX2}, {"q_x_s", EX_QX2}})
                if (n.rfind(pre, 0) == 0) {
                    if (!(sigma2_ > 0.0) || std::abs(num(n.substr(pre.size())) - sigma2_) > 1e-12)
                        throw std::runtime_error("FlatMLPClosure: input " + n + " needs sigma2 = " + n.substr(pre.size()));
                    e.kind = kind; ok = true; break;
                }
            if (!ok && n.size() > 3 && (n[0] == 'h' || n[0] == 'q') && n[1] == '_' && (n[2] == 'm' || n[2] == 'p')) {
                e.kind = (n[0] == 'h') ? EX_H : EX_Q; e.off = (n[2] == 'm' ? -1.0 : 1.0) * num(n.substr(3)); ok = true;
            }
        } catch (const std::invalid_argument&) { ok = false; }
        if (!ok) throw std::runtime_error("FlatMLPClosure: unsupported input " + n);
        ex_.push_back(e);
    }
    for (auto& e : ex_)
        if (e.kind == EX_Q) {
            for (std::size_t k = 0; k < ex_.size(); ++k)
                if (ex_[k].kind == EX_H && ex_[k].off == e.off) e.pair = int(k);
            if (e.pair < 0) throw std::runtime_error("FlatMLPClosure: input " + e.name + " without its h input");
        }
    // flat-film table (n0_table = 0 disables it and evaluates N(h, h^3, 0, 0, 0) per cell, as before)
    const bool tab = !kv.count("n0_table") || std::stoi(kv["n0_table"]) != 0;
    if (tab) {
        const int below = int(std::lround((1.0 - 0.02) / tdh_)), above = int(std::lround((8.0 - 1.0) / tdh_));
        t0_ = 1.0 - below * tdh_; nt_ = below + above + 1;
        Field hh(nt_), h3(nt_), zero(nt_, 0.0);
        for (int j = 0; j < nt_; ++j) { hh[j] = (j == below) ? 1.0 : t0_ + j * tdh_; h3[j] = hh[j] * hh[j] * hh[j]; }
        std::vector<const double*> c0;
        for (const auto& n : mlp_->inputs()) {
            const ExKind k = flat_kind(n);
            c0.push_back(k == EX_H ? hh.data() : k == EX_Q ? h3.data() : (n == "Re" || n == "Ca" || n == "angle") ? nullptr : zero.data());
        }
        n0_.resize(nt_);
        if (fast_)   // same arithmetic as the cell loop, so N(1, 1, 0, 0, 0) - N0(1) is exactly 0 (uniform film exact)
            for (int j = 0; j < nt_; j += MLP::BLK) mlp_->eval_block(c0, j, std::min(MLP::BLK, nt_ - j), &n0_[j], p);
        else
            for (int j = 0; j < nt_; ++j) n0_[j] = mlp_->eval(c0, j, p);
    }
    std::string sg;
    const char* cname[NCLIP] = {"clip_h", "clip_dq", "clip_h_x", "clip_q_x", "clip_h_xx"};
    for (int k = 0; k < NCLIP; ++k)
        if (kv.count(cname[k])) {
            std::istringstream ss(kv[cname[k]]);
            if (!(ss >> clo_[k] >> chi_[k]) || !(clo_[k] < chi_[k])) throw std::runtime_error("FlatMLPClosure: bad " + std::string(cname[k]));
            clip_[k] = true; sg += std::string(" ") + cname[k] + " [" + std::to_string(clo_[k]) + ", " + std::to_string(chi_[k]) + "]";
        }
    for (auto& e : ex_)
        if (e.kind == EX_HX2 || e.kind == EX_QX2 || e.kind == EX_HXX2 || e.kind == EX_QXX) {  // QXX
            const std::string key = "clip_" + e.name;
            if (kv.count(key)) {
                std::istringstream ss(kv[key]);
                if (!(ss >> e.lo >> e.hi) || !(e.lo < e.hi)) throw std::runtime_error("FlatMLPClosure: bad " + key);
                e.clip = true; sg += " " + key;
            }
        }
    if (kv.count("lin_qxx_poly")) {   // LINQXX
        std::istringstream ss(kv["lin_qxx_poly"]); double c[10];
        for (double& v : c) if (!(ss >> v)) throw std::runtime_error("FlatMLPClosure: lin_qxx_poly needs 10 coefficients");
        for (std::size_t k = 0; k < ex_.size(); ++k) if (ex_[k].kind == EX_QXX) kqxx_ = int(k);
        if (kqxx_ < 0) throw std::runtime_error("FlatMLPClosure: lin_qxx_poly without a q_xx input");
        const double p1 = std::log(p.Re) - std::log(60.0), p2 = (std::log(p.Ca) - std::log(0.01)) / 1.5, p3 = (p.theta - 0.8) / 0.6;
        const double ph[10] = {1.0, p1, p2, p3, p1 * p1, p2 * p2, p3 * p3, p1 * p2, p1 * p3, p2 * p3};
        for (int j = 0; j < 10; ++j) lin_e_ += c[j] * ph[j];
        linq_ = true;
    }
    if (kv.count("taper_h")) {
        std::istringstream ss(kv["taper_h"]);
        if (!(ss >> taper0_ >> taper1_) || !(taper0_ < taper1_)) throw std::runtime_error("FlatMLPClosure: bad taper_h");
        taper_ = true; sg += " taper_h " + std::to_string(taper0_) + "-" + std::to_string(taper1_);
    }
    auto vec = [&](const char* k) { std::vector<double> v; std::istringstream ss(kv.at(k)); double x; while (ss >> x) v.push_back(x); return v; };
    if (kv.count("env_h")) {
        env_h_ = vec("env_h"); env_qlo_ = vec("env_qlo"); env_qhi_ = vec("env_qhi");
        if (kv.count("env_dq")) env_dq_ = std::stod(kv["env_dq"]);
        if (env_h_.size() < 2 || env_qlo_.size() != env_h_.size() || env_qhi_.size() != env_h_.size() || !(env_dq_ > 0))
            throw std::runtime_error("FlatMLPClosure: bad env_h / env_qlo / env_qhi / env_dq");
        for (size_t j = 1; j < env_h_.size(); ++j)
            if (!(env_h_[j] > env_h_[j - 1])) throw std::runtime_error("FlatMLPClosure: env_h not increasing");
        env_ = true; sg += " envelope(" + std::to_string(env_h_.size()) + " nodes, dq " + std::to_string(env_dq_) + ")";
    }
    if (kv.count("fade_h")) {
        std::istringstream ss(kv["fade_h"]);
        if (!(ss >> fadeh1_ >> fadeh2_) || !(fadeh1_ < fadeh2_)) throw std::runtime_error("FlatMLPClosure: bad fade_h");
        fadeh_ = true; sg += " fade_h " + std::to_string(fadeh1_) + "-" + std::to_string(fadeh2_);
    }
    desc_ = std::string(flat_ ? "" : "[flat_subtract = 0: plain MLP] ") + "Flat-film-exact source MLP: " + kv.at("flat_mlp") + ", sigma " + std::to_string(sigma_) +
            " (S = N(state) - N(h, h^3, 0, 0, 0))" +
            (tab ? ", N0 tabulated h " + std::to_string(t0_) + "-" + std::to_string(t0_ + (nt_ - 1) * tdh_) : ", N0 direct") +
            (ex_.empty() ? "" : "; " + std::to_string(ex_.size()) + " neighbourhood inputs (sigma2 " + std::to_string(sigma2_) + ")") +
            (sg.empty() ? "" : "; safeguard:" + sg) + (fast_ ? "; fast_mlp (single precision, blocks)" : "") +
            (linq_ ? "; linear q_xx term e = " + std::to_string(lin_e_) : "") + "\n";
}

double FlatMLPClosure::n0_of(double h, const Parameters& p) const {
    const double s = (h - t0_) / tdh_;
    if (nt_ > 1 && s >= 0.0 && s < nt_ - 1) {
        const int j = int(s); const double w = s - j;
        return (w == 0.0) ? n0_[j] : (1 - w) * n0_[j] + w * n0_[j + 1];
    }
    const double h3 = h * h * h, zero = 0.0;
    std::vector<const double*> c0;
    for (const auto& n : mlp_->inputs()) {
        const ExKind k = flat_kind(n);
        c0.push_back(k == EX_H ? &h : k == EX_Q ? &h3 : (n == "Re" || n == "Ca" || n == "angle") ? nullptr : &zero);
    }
    if (fast_) { double v; mlp_->eval_block(c0, 0, 1, &v, p); return v; }
    return mlp_->eval(c0, 0, p);
}

double FlatMLPClosure::env_weight(double h, double q) const {
    auto ss = [](double s) { s = std::min(std::max(s, 0.0), 1.0); return s * s * (3.0 - 2.0 * s); };
    double w = 1.0;
    if (fadeh_) w *= ss((fadeh2_ - h) / (fadeh2_ - fadeh1_));
    if (env_ && w > 0.0) {
        const size_t n = env_h_.size(); double lo, hi;
        if (h <= env_h_[0]) { lo = env_qlo_[0]; hi = env_qhi_[0]; }
        else if (h >= env_h_[n - 1]) { lo = env_qlo_[n - 1]; hi = env_qhi_[n - 1]; }
        else {
            const size_t j = size_t(std::upper_bound(env_h_.begin(), env_h_.end(), h) - env_h_.begin()) - 1;
            const double a = (h - env_h_[j]) / (env_h_[j + 1] - env_h_[j]);
            lo = (1 - a) * env_qlo_[j] + a * env_qlo_[j + 1]; hi = (1 - a) * env_qhi_[j] + a * env_qhi_[j + 1];
        }
        const double d = std::max({0.0, lo - q, q - hi});
        w *= ss(1.0 - d / env_dq_);
    }
    return w;
}

FlatMLPClosure::~FlatMLPClosure() = default;

FlatMLPClosure::ExKind FlatMLPClosure::flat_kind(const std::string& n) const {
    if (n == "h") return EX_H;
    if (n == "q") return EX_Q;
    for (const auto& e : ex_) if (e.name == n) return e.kind;
    return EX_HX2;
}

std::vector<Field> FlatMLPClosure::extra_fields(const Field& h, const Field& q, const Parameters& p) const {
    const int n = int(h.size()), lo = p.ng, hi = n - p.ng - 1;
    std::vector<Field> out;
    Field d2[3]; bool have[3] = {false, false, false};
    for (const auto& e : ex_) {
        if (e.kind == EX_QXX) { out.push_back(gauss_deriv_hN(q, sigma_, p.dx, 2)); continue; }  // QXX
        if (e.kind == EX_HX2 || e.kind == EX_QX2 || e.kind == EX_HXX2) {
            const int k = int(e.kind);
            if (!have[k]) {
                d2[k] = (e.kind == EX_HX2) ? gauss_deriv_hN(h, sigma2_, p.dx, 1) : (e.kind == EX_QX2) ? gauss_deriv_hN(q, sigma2_, p.dx, 1)
                                                                                      : gauss_deriv_hN(h, sigma2_, p.dx, 2);
                have[k] = true;
            }
            out.push_back(d2[k]);
        } else {   // F(x + a): linear interpolation, indices clamped to the interior
            const Field& F = (e.kind == EX_H) ? h : q;
            double s = e.off / p.dx;
            if (std::abs(s - std::round(s)) < 1e-9) s = std::round(s);
            const int i0 = int(std::floor(s)); const double w = s - i0;
            Field o(n);
            for (int i = 0; i < n; ++i) {
                const int j0 = std::min(std::max(i + i0, lo), hi), j1 = std::min(std::max(i + i0 + 1, lo), hi);
                o[i] = (w == 0.0) ? F[j0] : (1 - w) * F[j0] + w * F[j1];
            }
            out.push_back(std::move(o));
        }
    }
    return out;
}

void FlatMLPClosure::add_source(Field& rhs_q, const Field& h, const Field& q, const Parameters& p) const {
    const Field hx = gauss_deriv_hN(h, sigma_, p.dx, 1), qx = gauss_deriv_hN(q, sigma_, p.dx, 1),
                hxx = gauss_deriv_hN(h, sigma_, p.dx, 2);
    const int nx = int(h.size());
    const bool any_clip = clip_[CH] || clip_[CDQ] || clip_[CHX] || clip_[CQX] || clip_[CHXX];
    if (any_clip || taper_ || env_ || fadeh_) {   // safeguarded path; the plain path below is unchanged (bit for bit)
        auto cl = [&](int k, double v) { return clip_[k] ? std::min(std::max(v, clo_[k]), chi_[k]) : v; };
        Field hc(nx), qc(nx), hxc(nx), qxc(nx), hxxc(nx);
        for (int i = 0; i < nx; ++i) {
            hc[i] = cl(CH, h[i]);
            qc[i] = hc[i] * hc[i] * hc[i] + cl(CDQ, q[i] - h[i] * h[i] * h[i]);
            hxc[i] = cl(CHX, hx[i]); qxc[i] = cl(CQX, qx[i]); hxxc[i] = cl(CHXX, hxx[i]);
        }
        std::vector<Field> E = extra_fields(h, q, p);
        if (!ex_.empty()) {   // clamp the neighbourhood inputs (offset q against its unclamped offset h, as the local q)
            std::vector<Field> R = E;
            for (std::size_t k = 0; k < ex_.size(); ++k) {
                const Extra& e = ex_[k];
                for (int i = 0; i < nx; ++i) {
                    if (e.kind == EX_H) E[k][i] = cl(CH, R[k][i]);
                    else if (e.kind == EX_Q) {
                        const double ha = R[e.pair][i], hac = cl(CH, ha);
                        E[k][i] = hac * hac * hac + cl(CDQ, R[k][i] - ha * ha * ha);
                    } else if (e.clip) E[k][i] = std::min(std::max(R[k][i], e.lo), e.hi);
                }
            }
        }
        std::vector<const double*> c1;
        for (const auto& n : mlp_->inputs()) {
            const double* c = n == "h" ? hc.data() : n == "q" ? qc.data() : n == "h_x" ? hxc.data() : n == "q_x" ? qxc.data()
                            : n == "h_xx" ? hxxc.data() : nullptr;
            for (std::size_t k = 0; k < ex_.size(); ++k) if (ex_[k].name == n) c = E[k].data();
            c1.push_back(c);
        }
        Field S;   // FASTMLP: network output for every interior cell, in blocks of MLP::BLK
        if (fast_) {
            S.assign(nx, 0.0);
            const int i0 = p.ng, i1 = nx - p.ng, nb = (i1 - i0 + MLP::BLK - 1) / MLP::BLK;
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < nb; ++b) { const int s = i0 + b * MLP::BLK; mlp_->eval_block(c1, s, std::min(MLP::BLK, i1 - s), &S[s], p); }
        }
        #pragma omp parallel for schedule(static)
        for (int i = p.ng; i < nx - p.ng; ++i) {
            double w = 1.0;
            if (taper_) {
                const double s = std::min(std::max((h[i] - taper0_) / (taper1_ - taper0_), 0.0), 1.0);
                w = s * s * (3.0 - 2.0 * s);
            }
            if ((env_ || fadeh_) && w > 0.0) w *= env_weight(h[i], q[i]);
            if (w > 0.0) rhs_q[i] -= scale_ * w * ((fast_ ? S[i] : mlp_->eval(c1, i, p)) - (flat_ ? n0_of(hc[i], p) : 0.0)
                                                   + (linq_ ? lin_e_ * E[kqxx_][i] : 0.0));  // FLATSUB, LINQXX
        }
        return;
    }
    Field h3(nx), zero(nx, 0.0);
    for (int i = 0; i < nx; ++i) h3[i] = h[i] * h[i] * h[i];
    const std::vector<Field> E = extra_fields(h, q, p);
    std::vector<const double*> c1, c0;
    for (const auto& n : mlp_->inputs()) {
        if (n == "h") { c1.push_back(h.data()); c0.push_back(h.data()); }
        else if (n == "q") { c1.push_back(q.data()); c0.push_back(h3.data()); }
        else if (n == "h_x") { c1.push_back(hx.data()); c0.push_back(zero.data()); }
        else if (n == "q_x") { c1.push_back(qx.data()); c0.push_back(zero.data()); }
        else if (n == "h_xx") { c1.push_back(hxx.data()); c0.push_back(zero.data()); }
        else {
            const double* c = nullptr; const double* f0 = nullptr;
            for (std::size_t k = 0; k < ex_.size(); ++k)
                if (ex_[k].name == n) { c = E[k].data(); f0 = ex_[k].kind == EX_H ? h.data() : ex_[k].kind == EX_Q ? h3.data() : zero.data(); }
            c1.push_back(c); c0.push_back(f0);
        }
    }
    Field S;   // FASTMLP
    if (fast_) {
        S.assign(nx, 0.0);
        const int i0 = p.ng, i1 = nx - p.ng, nb = (i1 - i0 + MLP::BLK - 1) / MLP::BLK;
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < nb; ++b) { const int s = i0 + b * MLP::BLK; mlp_->eval_block(c1, s, std::min(MLP::BLK, i1 - s), &S[s], p); }
    }
    #pragma omp parallel for schedule(static)
    for (int i = p.ng; i < nx - p.ng; ++i) {
        double n0;
        const double s = (h[i] - t0_) / tdh_;
        if (nt_ > 1 && s >= 0.0 && s < nt_ - 1) {
            const int j = int(s); const double w = s - j;
            n0 = (w == 0.0) ? n0_[j] : (1 - w) * n0_[j] + w * n0_[j + 1];
        } else if (fast_) mlp_->eval_block(c0, i, 1, &n0, p);
        else n0 = mlp_->eval(c0, i, p);
        if (!flat_) n0 = 0.0;  // FLATSUB
        rhs_q[i] -= scale_ * ((fast_ ? S[i] : mlp_->eval(c1, i, p)) - n0 + (linq_ ? lin_e_ * E[kqxx_][i] : 0.0));  // LINQXX
    }
}
