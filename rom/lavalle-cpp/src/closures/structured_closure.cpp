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

FlatMLPClosure::FlatMLPClosure(const std::string& config_file, const Parameters& p) {
    auto kv = read_kv(config_file);
    mlp_ = std::make_unique<MLP>(kv.at("flat_mlp"));
    if (kv.count("sigma")) sigma_ = std::stod(kv["sigma"]);
    for (const auto& n : mlp_->inputs())
        if (n != "h" && n != "q" && n != "h_x" && n != "q_x" && n != "h_xx" && n != "Re" && n != "Ca" && n != "angle")
            throw std::runtime_error("FlatMLPClosure: unsupported input " + n);
    // flat-film table (n0_table = 0 disables it and evaluates N(h, h^3, 0, 0, 0) per cell, as before)
    const bool tab = !kv.count("n0_table") || std::stoi(kv["n0_table"]) != 0;
    if (tab) {
        const int below = int(std::lround((1.0 - 0.02) / tdh_)), above = int(std::lround((8.0 - 1.0) / tdh_));
        t0_ = 1.0 - below * tdh_; nt_ = below + above + 1;
        Field hh(nt_), h3(nt_), zero(nt_, 0.0);
        for (int j = 0; j < nt_; ++j) { hh[j] = (j == below) ? 1.0 : t0_ + j * tdh_; h3[j] = hh[j] * hh[j] * hh[j]; }
        std::vector<const double*> c0;
        for (const auto& n : mlp_->inputs())
            c0.push_back(n == "h" ? hh.data() : n == "q" ? h3.data() : (n == "Re" || n == "Ca" || n == "angle") ? nullptr : zero.data());
        n0_.resize(nt_);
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
    desc_ = "Flat-film-exact source MLP: " + kv.at("flat_mlp") + ", sigma " + std::to_string(sigma_) +
            " (S = N(state) - N(h, h^3, 0, 0, 0))" +
            (tab ? ", N0 tabulated h " + std::to_string(t0_) + "-" + std::to_string(t0_ + (nt_ - 1) * tdh_) : ", N0 direct") +
            (sg.empty() ? "" : "; safeguard:" + sg) + "\n";
}

double FlatMLPClosure::n0_of(double h, const Parameters& p) const {
    const double s = (h - t0_) / tdh_;
    if (nt_ > 1 && s >= 0.0 && s < nt_ - 1) {
        const int j = int(s); const double w = s - j;
        return (w == 0.0) ? n0_[j] : (1 - w) * n0_[j] + w * n0_[j + 1];
    }
    const double h3 = h * h * h, zero = 0.0;
    std::vector<const double*> c0;
    for (const auto& n : mlp_->inputs())
        c0.push_back(n == "h" ? &h : n == "q" ? &h3 : (n == "Re" || n == "Ca" || n == "angle") ? nullptr : &zero);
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
        std::vector<const double*> c1;
        for (const auto& n : mlp_->inputs())
            c1.push_back(n == "h" ? hc.data() : n == "q" ? qc.data() : n == "h_x" ? hxc.data() : n == "q_x" ? qxc.data()
                         : n == "h_xx" ? hxxc.data() : nullptr);
        #pragma omp parallel for schedule(static)
        for (int i = p.ng; i < nx - p.ng; ++i) {
            double w = 1.0;
            if (taper_) {
                const double s = std::min(std::max((h[i] - taper0_) / (taper1_ - taper0_), 0.0), 1.0);
                w = s * s * (3.0 - 2.0 * s);
            }
            if ((env_ || fadeh_) && w > 0.0) w *= env_weight(h[i], q[i]);
            if (w > 0.0) rhs_q[i] -= w * (mlp_->eval(c1, i, p) - n0_of(hc[i], p));
        }
        return;
    }
    Field h3(nx), zero(nx, 0.0);
    for (int i = 0; i < nx; ++i) h3[i] = h[i] * h[i] * h[i];
    std::vector<const double*> c1, c0;
    for (const auto& n : mlp_->inputs()) {
        if (n == "h") { c1.push_back(h.data()); c0.push_back(h.data()); }
        else if (n == "q") { c1.push_back(q.data()); c0.push_back(h3.data()); }
        else if (n == "h_x") { c1.push_back(hx.data()); c0.push_back(zero.data()); }
        else if (n == "q_x") { c1.push_back(qx.data()); c0.push_back(zero.data()); }
        else if (n == "h_xx") { c1.push_back(hxx.data()); c0.push_back(zero.data()); }
        else { c1.push_back(nullptr); c0.push_back(nullptr); }
    }
    #pragma omp parallel for schedule(static)
    for (int i = p.ng; i < nx - p.ng; ++i) {
        double n0;
        const double s = (h[i] - t0_) / tdh_;
        if (nt_ > 1 && s >= 0.0 && s < nt_ - 1) {
            const int j = int(s); const double w = s - j;
            n0 = (w == 0.0) ? n0_[j] : (1 - w) * n0_[j] + w * n0_[j + 1];
        } else n0 = mlp_->eval(c0, i, p);
        rhs_q[i] -= mlp_->eval(c1, i, p) - n0;
    }
}
