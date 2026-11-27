#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernel_api.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Alignment {
  std::vector<std::string> names;
  std::vector<std::string> seqs;
  int taxa = 0;
  int sites = 0;
  int states = 4;
};

struct Edge {
  int to;
  double length;
};

struct Tree {
  int leaves;
  int root = -1;
  std::vector<std::vector<Edge>> adj;

  explicit Tree(int n) : leaves(n), adj(2 * n - 2) {}

  void add_edge(int a, int b, double length) {
    length = std::clamp(length, 1e-6, 8.0);
    adj[a].push_back({b, length});
    adj[b].push_back({a, length});
  }
};

double seconds_since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

std::string trim_cr(std::string s) {
  if (!s.empty() && s.back() == '\r') s.pop_back();
  return s;
}

Alignment read_fasta(const std::string &path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open alignment: " + path);
  Alignment a;
  std::string line, current;
  while (std::getline(in, line)) {
    line = trim_cr(std::move(line));
    if (line.empty()) continue;
    if (line[0] == '>') {
      if (!a.names.empty()) a.seqs.push_back(std::move(current));
      current.clear();
      std::string name = line.substr(1);
      const auto first = name.find_first_not_of(" \t");
      const auto last = name.find_last_not_of(" \t");
      if (first == std::string::npos) throw std::runtime_error("empty FASTA name");
      name = name.substr(first, last - first + 1);
      a.names.push_back(std::move(name));
    } else {
      if (a.names.empty()) throw std::runtime_error("sequence before first FASTA header");
      for (unsigned char c : line) {
        if (c != ' ' && c != '\t') current.push_back(static_cast<char>(std::toupper(c)));
      }
    }
  }
  if (!a.names.empty()) a.seqs.push_back(std::move(current));
  if (a.names.size() < 3 || a.seqs.size() != a.names.size())
    throw std::runtime_error("alignment must contain at least three named sequences");
  a.taxa = static_cast<int>(a.names.size());
  a.sites = static_cast<int>(a.seqs[0].size());
  if (a.sites == 0) throw std::runtime_error("alignment has zero columns");
  std::unordered_set<std::string> unique;
  for (int i = 0; i < a.taxa; ++i) {
    if (static_cast<int>(a.seqs[i].size()) != a.sites)
      throw std::runtime_error("sequences have unequal aligned lengths");
    if (!unique.insert(a.names[i]).second)
      throw std::runtime_error("duplicate sequence name: " + a.names[i]);
  }
  const std::string dna_chars = "ACGTUNRYMKSWHBVDX?-.*";
  bool dna = true;
  for (const auto &s : a.seqs) {
    for (char c : s) {
      if (dna_chars.find(c) == std::string::npos) { dna = false; break; }
    }
    if (!dna) break;
  }
  a.states = dna ? 4 : 20;
  return a;
}

int state_code(char c, int states) {
  if (states == 4) {
    switch (c) {
      case 'A': return 0; case 'C': return 1; case 'G': return 2; case 'T': case 'U': return 3;
      default: return -1;
    }
  }
  static const std::string aa = "ARNDCQEGHILKMFPSTWYV";
  const auto p = aa.find(c);
  return p == std::string::npos ? -1 : static_cast<int>(p);
}

struct PackedAlignment {
  int words;
  int planes;
  // valid plane first, followed by low-to-high state-code bit planes.
  std::vector<std::uint64_t> bits;
};

PackedAlignment pack_alignment(const Alignment &a) {
  PackedAlignment p;
  p.words = (a.sites + 63) / 64;
  p.planes = (a.states == 4 ? 3 : 6);
  p.bits.assign(static_cast<std::size_t>(p.planes) * p.words * a.taxa, 0);
  for (int taxon = 0; taxon < a.taxa; ++taxon) {
    for (int site = 0; site < a.sites; ++site) {
      const int state = state_code(a.seqs[taxon][site], a.states);
      if (state < 0) continue;
      const int word = site >> 6;
      const std::uint64_t mask = std::uint64_t{1} << (site & 63);
      p.bits[(static_cast<std::size_t>(word) * a.taxa) + taxon] |= mask;
      for (int b = 0; b < p.planes - 1; ++b) {
        if ((state >> b) & 1) {
          const std::size_t idx = (static_cast<std::size_t>(b + 1) * p.words + word) * a.taxa + taxon;
          p.bits[idx] |= mask;
        }
      }
    }
  }
  return p;
}

inline int popcount64(std::uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(x);
#else
  int n = 0; while (x) { x &= x - 1; ++n; } return n;
#endif
}

double pair_distance(const std::uint64_t *bits, int n, int words, int states,
                     int i, int j, double alpha) {
  std::uint64_t valid_count = 0, mismatch = 0, transitions = 0, transversions = 0;
  const int code_planes = states == 4 ? 2 : 5;
  for (int w = 0; w < words; ++w) {
    const std::size_t base = static_cast<std::size_t>(w) * n;
    const std::uint64_t valid = bits[base + i] & bits[base + j];
    valid_count += popcount64(valid);
    if (states == 4) {
      const std::size_t p0 = (static_cast<std::size_t>(words) + w) * n;
      const std::size_t p1 = (static_cast<std::size_t>(2 * words) + w) * n;
      const std::uint64_t x0 = bits[p0 + i] ^ bits[p0 + j];
      const std::uint64_t x1 = bits[p1 + i] ^ bits[p1 + j];
      const std::uint64_t tv = valid & x0;
      const std::uint64_t ti = valid & ~x0 & x1;
      transversions += popcount64(tv);
      transitions += popcount64(ti);
    } else {
      std::uint64_t different = 0;
      for (int b = 0; b < code_planes; ++b) {
        const std::size_t bp = (static_cast<std::size_t>(b + 1) * words + w) * n;
        different |= bits[bp + i] ^ bits[bp + j];
      }
      mismatch += popcount64(valid & different);
    }
  }
  if (valid_count < 4) return 5.0;
  if (states == 4) {
    const double P = static_cast<double>(transitions) / valid_count;
    const double Q = static_cast<double>(transversions) / valid_count;
    const double x = 1.0 - 2.0 * P - Q;
    const double y = 1.0 - 2.0 * Q;
    if (x <= 1e-6 || y <= 1e-6) return 5.0;
    const double d = 0.5 * alpha * (std::pow(x, -1.0 / alpha) - 1.0)
                   + 0.25 * alpha * (std::pow(y, -1.0 / alpha) - 1.0);
    return std::clamp(d, 1e-7, 5.0);
  }
  const double mismatch_fraction = static_cast<double>(mismatch) / valid_count;
  const double remaining = 1.0 - (20.0 / 19.0) * mismatch_fraction;
  if (remaining <= 1e-4) return 5.0;
  const double d = (19.0 / 20.0) * alpha *
                   (std::pow(remaining, -1.0 / alpha) - 1.0);
  return std::clamp(d, 1e-7, 5.0);
}

Tree result_to_tree(int n, const NjResultBuffers &r) {
  Tree tree(n);
  for (int step = 0; step < n - 3; ++step) {
    const int parent = n + step;
    tree.add_edge(parent, r.child_a[step], r.length_a[step]);
    tree.add_edge(parent, r.child_b[step], r.length_b[step]);
  }
  tree.root = 2 * n - 3;
  for (int k = 0; k < 3; ++k)
    tree.add_edge(tree.root, r.final_nodes[k], r.final_lengths[k]);
  return tree;
}

Tree cpu_neighbor_joining(const PackedAlignment &p, const Alignment &a, int threads,
                          double alpha, bool approximate) {
  const int n = a.taxa;
  std::vector<float> d(static_cast<std::size_t>(n) * n, 0.0f);
#ifdef _OPENMP
  omp_set_num_threads(threads);
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const float x = static_cast<float>(pair_distance(p.bits.data(), n, p.words, a.states, i, j, alpha));
      d[static_cast<std::size_t>(i) * n + j] = x;
      d[static_cast<std::size_t>(j) * n + i] = x;
    }
  }
  std::vector<int> active(n), slot_node(n);
  std::vector<double> rows(n, 0.0);
  for (int i = 0; i < n; ++i) {
    active[i] = slot_node[i] = i;
    for (int j = 0; j < n; ++j) rows[i] += d[static_cast<std::size_t>(i) * n + j];
  }
  std::vector<int> ca(std::max(0, n - 3)), cb(std::max(0, n - 3));
  std::vector<double> la(std::max(0, n - 3)), lb(std::max(0, n - 3));

  // The bounded candidate mode is a CPU safety valve for very large inputs.
  // CUDA mode always scans the exact NJ criterion.
  constexpr int kCandidates = 16;
  std::vector<std::vector<int>> near;
  if (approximate) {
    near.resize(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int ii = 0; ii < n; ++ii) {
      std::vector<std::pair<float, int>> v;
      v.reserve(n - 1);
      for (int jj = 0; jj < n; ++jj) if (ii != jj)
        v.emplace_back(d[static_cast<std::size_t>(ii) * n + jj], jj);
      const int keep = std::min(kCandidates, static_cast<int>(v.size()));
      std::partial_sort(v.begin(), v.begin() + keep, v.end());
      for (int q = 0; q < keep; ++q) near[ii].push_back(v[q].second);
    }
  }

  for (int step = 0; static_cast<int>(active.size()) > 3; ++step) {
    const int k = static_cast<int>(active.size());
    double best = std::numeric_limits<double>::infinity();
    int ai = -1, bj = -1;
    if (!approximate) {
#ifdef _OPENMP
#pragma omp parallel
      {
        double local_best = std::numeric_limits<double>::infinity();
        int local_a = -1, local_b = -1;
#pragma omp for schedule(static)
        for (int x = 0; x < k; ++x) {
          const int i = active[x];
          for (int y = x + 1; y < k; ++y) {
            const int j = active[y];
            const double q = (k - 2.0) * d[static_cast<std::size_t>(i) * n + j] - rows[i] - rows[j];
            if (q < local_best) { local_best = q; local_a = i; local_b = j; }
          }
        }
#pragma omp critical
        if (local_best < best) { best = local_best; ai = local_a; bj = local_b; }
      }
#else
      for (int x = 0; x < k; ++x) for (int y = x + 1; y < k; ++y) {
        const int i = active[x], j = active[y];
        const double q = (k - 2.0) * d[static_cast<std::size_t>(i) * n + j] - rows[i] - rows[j];
        if (q < best) { best = q; ai = i; bj = j; }
      }
#endif
    } else {
      std::vector<unsigned char> is_active(n, 0);
      for (int x : active) is_active[x] = 1;
      for (int i : active) {
        for (int j : near[i]) if (is_active[j] && i != j) {
          const double q = (k - 2.0) * d[static_cast<std::size_t>(i) * n + j] - rows[i] - rows[j];
          if (q < best) { best = q; ai = i; bj = j; }
        }
      }
      if (ai < 0) { ai = active[0]; bj = active[1]; }
    }
    const double dij = d[static_cast<std::size_t>(ai) * n + bj];
    double limb_a = 0.5 * dij + (rows[ai] - rows[bj]) / (2.0 * (k - 2));
    double limb_b = dij - limb_a;
    limb_a = std::clamp(limb_a, 1e-6, 8.0);
    limb_b = std::clamp(limb_b, 1e-6, 8.0);
    ca[step] = slot_node[ai]; cb[step] = slot_node[bj];
    la[step] = limb_a; lb[step] = limb_b;
    slot_node[ai] = n + step;

    double new_sum = 0.0;
    for (int x : active) if (x != ai && x != bj) {
      const double dia = d[static_cast<std::size_t>(ai) * n + x];
      const double dib = d[static_cast<std::size_t>(bj) * n + x];
      const float dn = static_cast<float>(std::max(0.0, 0.5 * (dia + dib - dij)));
      d[static_cast<std::size_t>(ai) * n + x] = dn;
      d[static_cast<std::size_t>(x) * n + ai] = dn;
      rows[x] += static_cast<double>(dn) - dia - dib;
      new_sum += dn;
      if (approximate) {
        auto &v = near[x];
        v.push_back(ai);
        std::sort(v.begin(), v.end(), [&](int u, int v2) {
          return d[static_cast<std::size_t>(x) * n + u] < d[static_cast<std::size_t>(x) * n + v2];
        });
        v.erase(std::unique(v.begin(), v.end()), v.end());
        if (static_cast<int>(v.size()) > kCandidates) v.resize(kCandidates);
      }
    }
    rows[ai] = new_sum;
    if (approximate) {
      near[ai].clear();
      std::vector<std::pair<float, int>> v;
      for (int x : active) if (x != ai && x != bj)
        v.emplace_back(d[static_cast<std::size_t>(ai) * n + x], x);
      const int keep = std::min(kCandidates, static_cast<int>(v.size()));
      std::partial_sort(v.begin(), v.begin() + keep, v.end());
      for (int q = 0; q < keep; ++q) near[ai].push_back(v[q].second);
    }
    active.erase(std::find(active.begin(), active.end(), bj));
  }
  NjResultBuffers out{};
  out.child_a = ca.data(); out.child_b = cb.data();
  out.length_a = la.data(); out.length_b = lb.data();
  for (int q = 0; q < 3; ++q) out.final_nodes[q] = slot_node[active[q]];
  const double d01 = d[static_cast<std::size_t>(active[0]) * n + active[1]];
  const double d02 = d[static_cast<std::size_t>(active[0]) * n + active[2]];
  const double d12 = d[static_cast<std::size_t>(active[1]) * n + active[2]];
  out.final_lengths[0] = std::clamp(0.5 * (d01 + d02 - d12), 1e-6, 8.0);
  out.final_lengths[1] = std::clamp(d01 - out.final_lengths[0], 1e-6, 8.0);
  out.final_lengths[2] = std::clamp(d02 - out.final_lengths[0], 1e-6, 8.0);
  return result_to_tree(n, out);
}

std::string quote_name(const std::string &name) {
  bool safe = !name.empty();
  for (unsigned char c : name) {
    if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) { safe = false; break; }
  }
  if (safe) return name;
  std::string out = "'";
  for (char c : name) out += (c == '\'' ? "''" : std::string(1, c));
  out += "'";
  return out;
}

void write_subtree(std::ostream &out, const Tree &tree, const Alignment &a,
                   int node, int parent) {
  if (node < tree.leaves) {
    out << quote_name(a.names[node]);
    return;
  }
  out << '(';
  bool first = true;
  for (const auto &e : tree.adj[node]) if (e.to != parent) {
    if (!first) out << ',';
    first = false;
    write_subtree(out, tree, a, e.to, node);
    out << ':' << std::setprecision(10) << e.length;
  }
  out << ')';
}

void write_tree(const std::string &path, const Tree &tree, const Alignment &a) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot open output tree: " + path);
  write_subtree(out, tree, a, tree.root, -1);
  out << ";\n";
  if (!out) throw std::runtime_error("failed while writing output tree");
}

Tree gpu_neighbor_joining(const PackedAlignment &p, const Alignment &a, double alpha) {
#ifdef NBB_CUDA
  const int m = std::max(0, a.taxa - 3);
  std::vector<int> ca(m), cb(m);
  std::vector<double> la(m), lb(m);
  NjResultBuffers r{};
  r.child_a = ca.data(); r.child_b = cb.data();
  r.length_a = la.data(); r.length_b = lb.data();
  char message[512]{};
  if (!nbb_cuda_neighbor_joining(p.bits.data(), a.taxa, p.words, a.states,
                                 alpha, r, message, sizeof(message)))
    throw std::runtime_error(std::string("CUDA neighbor joining failed: ") + message);
  return result_to_tree(a.taxa, r);
#else
  (void)p; (void)a; (void)alpha;
  throw std::runtime_error("CUDA support was not compiled");
#endif
}

struct ReversibleModel {
  int states = 0;
  int categories = 4;
  std::vector<double> pi;
  std::vector<double> eigenvalues;
  std::vector<double> eigenvectors;
  std::vector<double> rates;
};

std::vector<std::uint32_t> encode_observations(const Alignment &a) {
  std::vector<std::uint32_t> obs(static_cast<std::size_t>(a.taxa) * a.sites);
  const std::uint32_t all = a.states == 20 ? ((1u << 20) - 1u) : 15u;
  for (int site = 0; site < a.sites; ++site) for (int taxon = 0; taxon < a.taxa; ++taxon) {
    const char c = a.seqs[taxon][site];
    const int s = state_code(c, a.states);
    std::uint32_t mask = s >= 0 ? (1u << s) : all;
    if (a.states == 4) {
      switch (c) {
        case 'R': mask = (1u << 0) | (1u << 2); break;
        case 'Y': mask = (1u << 1) | (1u << 3); break;
        case 'M': mask = (1u << 0) | (1u << 1); break;
        case 'K': mask = (1u << 2) | (1u << 3); break;
        case 'S': mask = (1u << 1) | (1u << 2); break;
        case 'W': mask = (1u << 0) | (1u << 3); break;
        case 'B': mask = (1u << 1) | (1u << 2) | (1u << 3); break;
        case 'D': mask = (1u << 0) | (1u << 2) | (1u << 3); break;
        case 'H': mask = (1u << 0) | (1u << 1) | (1u << 3); break;
        case 'V': mask = (1u << 0) | (1u << 1) | (1u << 2); break;
        default: break;
      }
    } else {
      // State order is ARNDCQEGHILKMFPSTWYV.
      if (c == 'B') mask = (1u << 3) | (1u << 2);       // D or N
      else if (c == 'Z') mask = (1u << 6) | (1u << 5);  // E or Q
      else if (c == 'J') mask = (1u << 9) | (1u << 10); // I or L
    }
    obs[static_cast<std::size_t>(site) * a.taxa + taxon] = mask;
  }
  return obs;
}

void jacobi_symmetric(std::vector<double> matrix, int n,
                      std::vector<double> &values, std::vector<double> &vectors) {
  vectors.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) vectors[static_cast<std::size_t>(i) * n + i] = 1.0;
  for (int iteration = 0; iteration < 200 * n * n; ++iteration) {
    int p = 0, q = 1;
    double largest = 0.0;
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
      const double x = std::abs(matrix[static_cast<std::size_t>(i) * n + j]);
      if (x > largest) { largest = x; p = i; q = j; }
    }
    if (largest < 1e-13) break;
    const double app = matrix[static_cast<std::size_t>(p) * n + p];
    const double aqq = matrix[static_cast<std::size_t>(q) * n + q];
    const double apq = matrix[static_cast<std::size_t>(p) * n + q];
    const double angle = 0.5 * std::atan2(2.0 * apq, aqq - app);
    const double c = std::cos(angle), s = std::sin(angle);
    for (int k = 0; k < n; ++k) if (k != p && k != q) {
      const double akp = matrix[static_cast<std::size_t>(k) * n + p];
      const double akq = matrix[static_cast<std::size_t>(k) * n + q];
      const double np = c * akp - s * akq;
      const double nq = s * akp + c * akq;
      matrix[static_cast<std::size_t>(k) * n + p] = matrix[static_cast<std::size_t>(p) * n + k] = np;
      matrix[static_cast<std::size_t>(k) * n + q] = matrix[static_cast<std::size_t>(q) * n + k] = nq;
    }
    matrix[static_cast<std::size_t>(p) * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
    matrix[static_cast<std::size_t>(q) * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
    matrix[static_cast<std::size_t>(p) * n + q] = matrix[static_cast<std::size_t>(q) * n + p] = 0.0;
    for (int k = 0; k < n; ++k) {
      const double vkp = vectors[static_cast<std::size_t>(k) * n + p];
      const double vkq = vectors[static_cast<std::size_t>(k) * n + q];
      vectors[static_cast<std::size_t>(k) * n + p] = c * vkp - s * vkq;
      vectors[static_cast<std::size_t>(k) * n + q] = s * vkp + c * vkq;
    }
  }
  values.resize(n);
  for (int i = 0; i < n; ++i) values[i] = matrix[static_cast<std::size_t>(i) * n + i];
}

ReversibleModel make_model(const Alignment &a, const Tree *starting_tree = nullptr) {
  ReversibleModel m;
  m.states = a.states;
  const int s = m.states;
  m.pi.assign(s, 1.0);
  double total = s;
  for (const auto &seq : a.seqs) for (char c : seq) {
    const int x = state_code(c, s);
    if (x >= 0) { m.pi[x] += 1.0; total += 1.0; }
  }
  for (double &x : m.pi) x /= total;
  std::vector<double> exchange(static_cast<std::size_t>(s) * s, 1.0);
  if (s == 4) {
    // A six-rate GTR parameterization, initialized to a transition-rich model.
    double transition_rate = 2.5;
    if (const char *kappa_env = std::getenv("NBB_KAPPA")) {
      const double candidate = std::strtod(kappa_env, nullptr);
      if (candidate >= 0.1 && candidate <= 20.0) transition_rate = candidate;
    }
    exchange[0 * s + 2] = exchange[2 * s + 0] = transition_rate;
    exchange[1 * s + 3] = exchange[3 * s + 1] = transition_rate;
    if (starting_tree && std::getenv("NBB_EMPIRICAL_GTR")) {
      std::array<double, 16> changes{};
      int pair_count = 0;
      for (int u = a.taxa; u < static_cast<int>(starting_tree->adj.size()); ++u) {
        std::vector<int> leaf_neighbors;
        for (const auto &e : starting_tree->adj[u]) if (e.to < a.taxa) leaf_neighbors.push_back(e.to);
        for (int x = 0; x < static_cast<int>(leaf_neighbors.size()); ++x)
          for (int y = x + 1; y < static_cast<int>(leaf_neighbors.size()); ++y) {
            const int left = leaf_neighbors[x], right = leaf_neighbors[y];
            for (int site = 0; site < a.sites; ++site) {
              const int i = state_code(a.seqs[left][site], 4);
              const int j = state_code(a.seqs[right][site], 4);
              if (i >= 0 && j >= 0 && i != j) changes[std::min(i,j) * 4 + std::max(i,j)] += 1.0;
            }
            ++pair_count;
          }
      }
      double differing = 0.0;
      for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j)
        differing += changes[i * 4 + j];
      if (pair_count >= 2 && differing >= 100.0) {
        const double prior = 0.15 * differing;
        double prior_norm = 0.0;
        for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j)
          prior_norm += exchange[i * 4 + j] * m.pi[i] * m.pi[j];
        for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) {
          const double expected = prior * exchange[i * 4 + j] * m.pi[i] * m.pi[j] / prior_norm;
          const double estimate = (changes[i * 4 + j] + expected) / (m.pi[i] * m.pi[j]);
          exchange[i * 4 + j] = exchange[j * 4 + i] = estimate;
        }
        double geometric = 0.0;
        for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j)
          geometric += std::log(exchange[i * 4 + j]);
        geometric = std::exp(geometric / 6.0);
        for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j)
          exchange[i * 4 + j] = exchange[j * 4 + i] /= geometric;
        std::cerr << "CinderTree model: empirical GTR rates=";
        for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j)
          std::cerr << (i || j != 1 ? "," : "") << std::setprecision(3) << exchange[i * 4 + j];
        std::cerr << " from " << pair_count << " close pairs\n";
      }
    }
  } else if (s == 20) {
    // LG exchangeabilities and stationary frequencies in the published PAML
    // lower-triangle order A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V.
    static constexpr double lg_lower[190] = {
      0.425093,
      0.276818,0.751878,
      0.395144,0.123954,5.076149,
      2.489084,0.534551,0.528768,0.062556,
      0.969894,2.807908,1.695752,0.523386,0.084808,
      1.038545,0.363970,0.541712,5.243870,0.003499,4.128591,
      2.066040,0.390192,1.437645,0.844926,0.569265,0.267959,0.348847,
      0.358858,2.426601,4.509238,0.927114,0.640543,4.813505,0.423881,0.311484,
      0.149830,0.126991,0.191503,0.010690,0.320627,0.072854,0.044265,0.008705,0.108882,
      0.395337,0.301848,0.068427,0.015076,0.594007,0.582457,0.069673,0.044261,0.366317,4.145067,
      0.536518,6.326067,2.145078,0.282959,0.013266,3.234294,1.807177,0.296636,0.697264,0.159069,0.137500,
      1.124035,0.484133,0.371004,0.025548,0.893680,1.672569,0.173735,0.139538,0.442472,4.273607,6.312358,0.656604,
      0.253701,0.052722,0.089525,0.017416,1.105251,0.035855,0.018811,0.089586,0.682139,1.112727,2.592692,0.023918,1.798853,
      1.177651,0.332533,0.161787,0.394456,0.075382,0.624294,0.419409,0.196961,0.508851,0.078281,0.249060,0.390322,0.099849,0.094464,
      4.727182,0.858151,4.008358,1.240275,2.784478,1.223828,0.611973,1.739990,0.990012,0.064105,0.182287,0.748683,0.346960,0.361819,1.338132,
      2.139501,0.578987,2.000679,0.425860,1.143480,1.080136,0.604545,0.129836,0.584262,1.033739,0.302936,1.136863,2.020366,0.165001,0.571468,6.472279,
      0.180717,0.593607,0.045376,0.029890,0.670128,0.236199,0.077852,0.268491,0.597054,0.111660,0.619632,0.049906,0.696175,2.457121,0.095131,0.248862,0.140825,
      0.218959,0.314440,0.612025,0.135107,1.165532,0.257336,0.120037,0.054679,5.306834,0.232523,0.299648,0.131932,0.481306,7.803902,0.089613,0.400547,0.245841,3.151815,
      2.547870,0.170887,0.083688,0.037967,1.959291,0.210332,0.245034,0.076701,0.119013,10.649107,1.702745,0.185202,1.898718,0.654683,0.296501,0.098369,2.188158,0.189510,0.249313
    };
    static constexpr double lg_pi[20] = {
      0.079066,0.055941,0.041977,0.053052,0.012937,0.040767,0.071586,0.057337,0.022355,0.062157,
      0.099081,0.064600,0.022951,0.042302,0.044040,0.061197,0.053287,0.012066,0.034155,0.069147
    };
    double pi_sum = 0.0;
    for (double x : lg_pi) pi_sum += x;
    for (int i = 0; i < 20; ++i) m.pi[i] = lg_pi[i] / pi_sum;
    int at = 0;
    for (int i = 1; i < 20; ++i) for (int j = 0; j < i; ++j) {
      exchange[i * 20 + j] = exchange[j * 20 + i] = lg_lower[at++];
    }
  }
  std::vector<double> q(static_cast<std::size_t>(s) * s, 0.0);
  for (int i = 0; i < s; ++i) for (int j = 0; j < s; ++j) if (i != j)
    q[static_cast<std::size_t>(i) * s + j] = exchange[static_cast<std::size_t>(i) * s + j] * m.pi[j];
  for (int i = 0; i < s; ++i) {
    double sum = 0.0;
    for (int j = 0; j < s; ++j) if (i != j) sum += q[static_cast<std::size_t>(i) * s + j];
    q[static_cast<std::size_t>(i) * s + i] = -sum;
  }
  double mean_rate = 0.0;
  for (int i = 0; i < s; ++i) mean_rate -= m.pi[i] * q[static_cast<std::size_t>(i) * s + i];
  for (double &x : q) x /= mean_rate;
  std::vector<double> sym(static_cast<std::size_t>(s) * s);
  for (int i = 0; i < s; ++i) for (int j = 0; j < s; ++j)
    sym[static_cast<std::size_t>(i) * s + j] =
      std::sqrt(m.pi[i]) * q[static_cast<std::size_t>(i) * s + j] / std::sqrt(m.pi[j]);
  jacobi_symmetric(std::move(sym), s, m.eigenvalues, m.eigenvectors);
  m.rates = {0.033387753, 0.251915917, 0.820268481, 2.894427849};
  if (const char *ml_alpha_env = std::getenv("NBB_ML_ALPHA")) {
    const double x = std::strtod(ml_alpha_env, nullptr);
    if (x < 0.4) m.rates = {0.005295306,0.104495109,0.595802838,3.294406747};
    else if (x < 0.6) m.rates = {0.033387753,0.251915918,0.820268482,2.894427847};
    else if (x < 0.85) m.rates = {0.074188275,0.363530196,0.924868408,2.637413121};
    else m.rates = {0.136953783,0.476751856,1.000000000,2.386294361};
  }
  return m;
}

struct NniEdge {
  int u, v;
  int a, b, c, d;
};

struct Orientation {
  int nodes = 0;
  std::vector<int> parent, depth, leaves;
  std::vector<int> up_nodes, up_offsets, down_nodes, down_offsets;
  std::vector<int> up_ref1, up_ref2, down_ref1, down_ref2;
  std::vector<int> edge_nodes, components;
  std::vector<double> edge_lengths;
  std::vector<NniEdge> nni;
};

int incoming_slot(const Orientation &o, int from, int to) {
  if (o.parent[from] == to) return from;
  if (o.parent[to] == from) return o.nodes + to;
  throw std::runtime_error("invalid directed message edge");
}

Orientation orient_tree(const Tree &tree) {
  Orientation o;
  o.nodes = static_cast<int>(tree.adj.size());
  const int vcount = o.nodes;
  o.parent.assign(vcount, -2); o.depth.assign(vcount, 0);
  o.edge_lengths.assign(vcount, 0.0);
  std::vector<int> order;
  order.reserve(vcount); order.push_back(tree.root); o.parent[tree.root] = -1;
  for (std::size_t at = 0; at < order.size(); ++at) {
    const int u = order[at];
    for (const auto &e : tree.adj[u]) if (e.to != o.parent[u]) {
      if (o.parent[e.to] != -2) throw std::runtime_error("internal topology is not a tree");
      o.parent[e.to] = u; o.depth[e.to] = o.depth[u] + 1;
      o.edge_lengths[e.to] = e.length; order.push_back(e.to);
    }
  }
  if (static_cast<int>(order.size()) != vcount) throw std::runtime_error("disconnected internal topology");
  std::vector<std::vector<int>> children(vcount);
  for (int u = 0; u < vcount; ++u) if (o.parent[u] >= 0) children[o.parent[u]].push_back(u);
  std::vector<int> height(vcount, 0);
  int max_height = 0, max_depth = 0;
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const int u = *it;
    for (int child : children[u]) height[u] = std::max(height[u], height[child] + 1);
    max_height = std::max(max_height, height[u]); max_depth = std::max(max_depth, o.depth[u]);
  }
  o.up_ref1.assign(vcount, -1); o.up_ref2.assign(vcount, -1);
  o.down_ref1.assign(vcount, -1); o.down_ref2.assign(vcount, -1);
  std::vector<std::vector<int>> by_height(max_height + 1), by_depth(max_depth + 1);
  for (int u = 0; u < vcount; ++u) {
    if (u < tree.leaves) o.leaves.push_back(u);
    else if (u != tree.root) {
      if (children[u].size() != 2) throw std::runtime_error("nonbinary internal node");
      o.up_ref1[u] = children[u][0]; o.up_ref2[u] = children[u][1];
      by_height[height[u]].push_back(u);
    }
    if (u != tree.root) by_depth[o.depth[u]].push_back(u);
  }
  o.up_offsets.push_back(0);
  for (int h = 1; h <= max_height; ++h) if (!by_height[h].empty()) {
    o.up_nodes.insert(o.up_nodes.end(), by_height[h].begin(), by_height[h].end());
    o.up_offsets.push_back(static_cast<int>(o.up_nodes.size()));
  }
  o.down_offsets.push_back(0);
  for (int dep = 1; dep <= max_depth; ++dep) if (!by_depth[dep].empty()) {
    o.down_nodes.insert(o.down_nodes.end(), by_depth[dep].begin(), by_depth[dep].end());
    o.down_offsets.push_back(static_cast<int>(o.down_nodes.size()));
  }
  for (int child = 0; child < vcount; ++child) if (o.parent[child] >= 0) {
    const int p = o.parent[child];
    std::vector<int> refs;
    for (const auto &e : tree.adj[p]) if (e.to != child)
      refs.push_back(incoming_slot(o, e.to, p));
    if (refs.size() != 2) throw std::runtime_error("invalid node degree in downward pass");
    o.down_ref1[child] = refs[0]; o.down_ref2[child] = refs[1];
  }
  for (int u = 0; u < vcount; ++u) {
    const int v = o.parent[u];
    if (v < tree.leaves || u < tree.leaves || v < 0) continue;
    std::vector<int> un, vn;
    for (const auto &e : tree.adj[u]) if (e.to != v) un.push_back(e.to);
    for (const auto &e : tree.adj[v]) if (e.to != u) vn.push_back(e.to);
    if (un.size() != 2 || vn.size() != 2) throw std::runtime_error("invalid NNI edge degree");
    o.edge_nodes.push_back(u);
    o.components.push_back(incoming_slot(o, un[0], u));
    o.components.push_back(incoming_slot(o, un[1], u));
    o.components.push_back(incoming_slot(o, vn[0], v));
    o.components.push_back(incoming_slot(o, vn[1], v));
    o.nni.push_back({u, v, un[0], un[1], vn[0], vn[1]});
  }
  o.up_nodes.resize(vcount, 0); o.down_nodes.resize(vcount, 0);
  return o;
}

int neighbor_index(const Tree &tree, int node, int neighbor) {
  for (int i = 0; i < static_cast<int>(tree.adj[node].size()); ++i)
    if (tree.adj[node][i].to == neighbor) return i;
  throw std::runtime_error("tree edge not found");
}

double tree_edge_length(const Tree &tree, int a, int b) {
  return tree.adj[a][neighbor_index(tree, a, b)].length;
}

void set_tree_edge_length(Tree &tree, int a, int b, double length) {
  length = std::clamp(length, 1e-6, 8.0);
  tree.adj[a][neighbor_index(tree, a, b)].length = length;
  tree.adj[b][neighbor_index(tree, b, a)].length = length;
}

void swap_subtrees(Tree &tree, int u, int v, int b, int x, double central_length) {
  const int iub = neighbor_index(tree, u, b), ibu = neighbor_index(tree, b, u);
  const int ivx = neighbor_index(tree, v, x), ixv = neighbor_index(tree, x, v);
  const double lb = tree.adj[u][iub].length, lx = tree.adj[v][ivx].length;
  tree.adj[u][iub] = {x, lx}; tree.adj[x][ixv] = {u, lx};
  tree.adj[v][ivx] = {b, lb}; tree.adj[b][ibu] = {v, lb};
  set_tree_edge_length(tree, u, v, central_length);
}

MlPlan make_ml_plan(const Orientation &o, const Alignment &a,
                    const std::vector<std::uint32_t> &obs,
                    const ReversibleModel &model, int batch) {
  MlPlan p{};
  p.observations = obs.data(); p.taxa = a.taxa; p.sites = a.sites;
  p.nodes = o.nodes; p.states = model.states; p.categories = model.categories;
  p.root = 2 * a.taxa - 3;
  p.leaves = o.leaves.data(); p.leaf_count = static_cast<int>(o.leaves.size());
  p.up_nodes = o.up_nodes.data(); p.up_offsets = o.up_offsets.data();
  p.up_levels = static_cast<int>(o.up_offsets.size()) - 1;
  p.down_nodes = o.down_nodes.data(); p.down_offsets = o.down_offsets.data();
  p.down_levels = static_cast<int>(o.down_offsets.size()) - 1;
  p.up_ref1 = o.up_ref1.data(); p.up_ref2 = o.up_ref2.data();
  p.down_ref1 = o.down_ref1.data(); p.down_ref2 = o.down_ref2.data();
  p.edge_nodes = o.edge_nodes.data(); p.components = o.components.data();
  p.edge_count = static_cast<int>(o.edge_nodes.size());
  p.edge_lengths = o.edge_lengths.data(); p.frequencies = model.pi.data();
  p.eigenvalues = model.eigenvalues.data(); p.eigenvectors = model.eigenvectors.data();
  p.rates = model.rates.data(); p.batch_sites = batch;
  return p;
}

int choose_likelihood_batch(int nodes, int states, int sites) {
  const std::size_t bytes_per_site = static_cast<std::size_t>(2) * nodes * 4 * (states + 1) * sizeof(float);
  const std::size_t target = std::size_t{1536} << 20;
  int batch = static_cast<int>(std::max<std::size_t>(8, target / std::max<std::size_t>(1, bytes_per_site)));
  batch = std::min({batch, sites, 1024});
  // Round down to a warp-friendly size when possible.
  if (batch >= 32) batch = (batch / 32) * 32;
  return std::max(1, batch);
}

inline std::size_t host_message_at(int slot, int cat, int state, int site,
                                   int cats, int states, int batch) {
  return (((static_cast<std::size_t>(slot) * cats + cat) * states + state) * batch + site);
}

inline std::size_t host_scale_at(int slot, int cat, int site, int cats, int batch) {
  return ((static_cast<std::size_t>(slot) * cats + cat) * batch + site);
}

void host_transition_matrices(const MlPlan &p, bool branch_mode,
                              std::vector<float> &current,
                              std::vector<float> &low,
                              std::vector<float> &high) {
  const int s = p.states, ccount = p.categories;
  const std::size_t count = static_cast<std::size_t>(p.nodes) * ccount * s * s;
  current.resize(count); low.resize(count); high.resize(count);
  const double low_factor = branch_mode ? 0.5 : 0.15;
  const double low_floor = branch_mode ? 1e-7 : 0.005;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int nc = 0; nc < p.nodes * ccount; ++nc) {
    const int node = nc / ccount, cat = nc % ccount;
    const double base = std::max(1e-7, p.edge_lengths[node]);
    const double times[3] = {base * p.rates[cat],
      std::max(low_floor, base * low_factor) * p.rates[cat],
      std::min(8.0, std::max(0.005, base * 2.0)) * p.rates[cat]};
    for (int i = 0; i < s; ++i) for (int j = 0; j < s; ++j) {
      double values[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < s; ++k) {
        const double uv = p.eigenvectors[i * s + k] * p.eigenvectors[j * s + k];
        for (int q = 0; q < 3; ++q) values[q] += uv * std::exp(p.eigenvalues[k] * times[q]);
      }
      const double ratio = std::sqrt(p.frequencies[j] / p.frequencies[i]);
      const std::size_t at = (static_cast<std::size_t>(nc) * s + i) * s + j;
      current[at] = static_cast<float>(std::max(0.0, values[0] * ratio));
      low[at] = static_cast<float>(std::max(0.0, values[1] * ratio));
      high[at] = static_cast<float>(std::max(0.0, values[2] * ratio));
    }
  }
}

double host_quartet_raw(const float v[4][20], int states, const double *pi,
                         const float *matrix, int xa, int xb, int ya, int yb) {
  double total = 0.0;
  for (int i = 0; i < states; ++i) {
    const double left = static_cast<double>(v[xa][i]) * v[xb][i] * pi[i];
    double right = 0.0;
    for (int j = 0; j < states; ++j)
      right += static_cast<double>(matrix[i * states + j]) * v[ya][j] * v[yb][j];
    total += left * right;
  }
  return std::max(total, 1e-300);
}

void cpu_ml_scores(const MlPlan &p, bool branch_mode, int threads,
                   std::vector<double> &out, double &elapsed,
                   std::size_t &peak_bytes) {
#ifdef _OPENMP
  omp_set_num_threads(threads);
#endif
  const auto started = Clock::now();
  std::vector<float> trans0, trans1, trans2;
  host_transition_matrices(p, branch_mode, trans0, trans1, trans2);
  const int batch = std::min(p.batch_sites, p.sites);
  const std::size_t message_count = static_cast<std::size_t>(2) * p.nodes * p.categories * p.states * batch;
  const std::size_t scale_count = static_cast<std::size_t>(2) * p.nodes * p.categories * batch;
  std::vector<float> messages(message_count), scales(scale_count);
  out.assign(static_cast<std::size_t>(3) * (p.edge_count + (branch_mode ? p.leaf_count : 0)), 0.0);
  for (int begin = 0; begin < p.sites; begin += batch) {
    const int site_count = std::min(batch, p.sites - begin);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t task = 0; task < static_cast<std::int64_t>(p.leaf_count) * site_count; ++task) {
      const int z = static_cast<int>(task / site_count), site = static_cast<int>(task % site_count);
      const int node = p.leaves[z];
      const std::uint32_t mask = p.observations[static_cast<std::size_t>(begin + site) * p.taxa + node];
      for (int c = 0; c < p.categories; ++c) {
        float values[20], norm = 0.0f;
        for (int i = 0; i < p.states; ++i) {
          float x = 0.0f;
          const std::size_t pb = ((static_cast<std::size_t>(node) * p.categories + c) * p.states + i) * p.states;
          for (int j = 0; j < p.states; ++j) if (mask & (1u << j)) x += trans0[pb + j];
          values[i] = x; norm = std::max(norm, x);
        }
        norm = std::max(norm, 1e-30f);
        for (int i = 0; i < p.states; ++i)
          messages[host_message_at(node, c, i, site, p.categories, p.states, batch)] = values[i] / norm;
        scales[host_scale_at(node, c, site, p.categories, batch)] = std::log(norm);
      }
    }
    auto combine_level = [&](const int *list, int first, int amount,
                             const int *r1, const int *r2, int offset) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (std::int64_t task = 0; task < static_cast<std::int64_t>(amount) * site_count; ++task) {
        const int z = static_cast<int>(task / site_count), site = static_cast<int>(task % site_count);
        const int node = list[first + z], a = r1[node], b = r2[node], out_slot = offset + node;
        for (int c = 0; c < p.categories; ++c) {
          float values[20], norm = 0.0f;
          for (int i = 0; i < p.states; ++i) {
            float x = 0.0f;
            const std::size_t pb = ((static_cast<std::size_t>(node) * p.categories + c) * p.states + i) * p.states;
            for (int j = 0; j < p.states; ++j)
              x += trans0[pb + j]
                 * messages[host_message_at(a, c, j, site, p.categories, p.states, batch)]
                 * messages[host_message_at(b, c, j, site, p.categories, p.states, batch)];
            values[i] = x; norm = std::max(norm, x);
          }
          norm = std::max(norm, 1e-30f);
          for (int i = 0; i < p.states; ++i)
            messages[host_message_at(out_slot, c, i, site, p.categories, p.states, batch)] = values[i] / norm;
          scales[host_scale_at(out_slot, c, site, p.categories, batch)] =
            scales[host_scale_at(a, c, site, p.categories, batch)] +
            scales[host_scale_at(b, c, site, p.categories, batch)] + std::log(norm);
        }
      }
    };
    for (int level = 0; level < p.up_levels; ++level)
      combine_level(p.up_nodes, p.up_offsets[level], p.up_offsets[level + 1] - p.up_offsets[level],
                    p.up_ref1, p.up_ref2, 0);
    for (int level = 0; level < p.down_levels; ++level)
      combine_level(p.down_nodes, p.down_offsets[level], p.down_offsets[level + 1] - p.down_offsets[level],
                    p.down_ref1, p.down_ref2, p.nodes);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int edge = 0; edge < p.edge_count; ++edge) {
      const int node = p.edge_nodes[edge];
      const int refs[4] = {p.components[4 * edge], p.components[4 * edge + 1],
                           p.components[4 * edge + 2], p.components[4 * edge + 3]};
      double sums[3] = {0.0, 0.0, 0.0};
      for (int site = 0; site < site_count; ++site) {
        double cat_scale[4], max_scale = -1e300;
        for (int c = 0; c < p.categories; ++c) {
          double x = 0.0;
          for (int q = 0; q < 4; ++q) x += scales[host_scale_at(refs[q], c, site, p.categories, batch)];
          cat_scale[c] = x; max_scale = std::max(max_scale, x);
        }
        double mixture[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < p.categories; ++c) {
          float v[4][20];
          for (int q = 0; q < 4; ++q) for (int s = 0; s < p.states; ++s)
            v[q][s] = messages[host_message_at(refs[q], c, s, site, p.categories, p.states, batch)];
          const std::size_t pb = (static_cast<std::size_t>(node) * p.categories + c) * p.states * p.states;
          const double w = std::exp(cat_scale[c] - max_scale);
          mixture[0] += w * host_quartet_raw(v, p.states, p.frequencies, trans0.data() + pb, 0, 1, 2, 3);
          if (branch_mode) {
            mixture[1] += w * host_quartet_raw(v, p.states, p.frequencies, trans1.data() + pb, 0, 1, 2, 3);
            mixture[2] += w * host_quartet_raw(v, p.states, p.frequencies, trans2.data() + pb, 0, 1, 2, 3);
          } else {
            mixture[1] += w * host_quartet_raw(v, p.states, p.frequencies, trans1.data() + pb, 0, 2, 1, 3);
            mixture[2] += w * host_quartet_raw(v, p.states, p.frequencies, trans1.data() + pb, 0, 3, 1, 2);
          }
        }
        for (int q = 0; q < 3; ++q)
          sums[q] += std::log(std::max(mixture[q] / p.categories, 1e-300)) + max_scale;
      }
      for (int q = 0; q < 3; ++q) out[3 * edge + q] += sums[q];
    }
    if (branch_mode) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
      for (int z = 0; z < p.leaf_count; ++z) {
        const int node = p.leaves[z], ra = p.down_ref1[node], rb = p.down_ref2[node];
        double sums[3] = {0.0, 0.0, 0.0};
        for (int site = 0; site < site_count; ++site) {
          double cat_scale[4], max_scale = -1e300;
          for (int c = 0; c < p.categories; ++c) {
            const double x = scales[host_scale_at(ra, c, site, p.categories, batch)] +
                             scales[host_scale_at(rb, c, site, p.categories, batch)];
            cat_scale[c] = x; max_scale = std::max(max_scale, x);
          }
          double mixture[3] = {0.0, 0.0, 0.0};
          const std::uint32_t mask = p.observations[static_cast<std::size_t>(begin + site) * p.taxa + node];
          for (int c = 0; c < p.categories; ++c) {
            const double weight = std::exp(cat_scale[c] - max_scale);
            const std::size_t pb = (static_cast<std::size_t>(node) * p.categories + c) * p.states * p.states;
            const float *matrices[3] = {trans0.data() + pb, trans1.data() + pb, trans2.data() + pb};
            for (int q = 0; q < 3; ++q) {
              double raw = 0.0;
              for (int j = 0; j < p.states; ++j) {
                double observed = 0.0;
                for (int i = 0; i < p.states; ++i) if (mask & (1u << i))
                  observed += matrices[q][j * p.states + i];
                raw += p.frequencies[j]
                     * messages[host_message_at(ra, c, j, site, p.categories, p.states, batch)]
                     * messages[host_message_at(rb, c, j, site, p.categories, p.states, batch)]
                     * observed;
              }
              mixture[q] += weight * std::max(raw, 1e-300);
            }
          }
          for (int q = 0; q < 3; ++q)
            sums[q] += std::log(std::max(mixture[q] / p.categories, 1e-300)) + max_scale;
        }
        const int output_edge = p.edge_count + z;
        for (int q = 0; q < 3; ++q) out[3 * output_edge + q] += sums[q];
      }
    }
  }
  peak_bytes = (trans0.size() + trans1.size() + trans2.size() + messages.size() + scales.size()) * sizeof(float);
  elapsed = seconds_since(started);
}

int apply_nni_scores(Tree &tree, const Orientation &o, const std::vector<double> &scores) {
  struct Choice { double gain; int edge; int which; };
  std::vector<Choice> choices;
  for (int e = 0; e < static_cast<int>(o.nni.size()); ++e) {
    int which = scores[3 * e + 1] >= scores[3 * e + 2] ? 1 : 2;
    const double gain = scores[3 * e + which] - scores[3 * e];
    if (std::isfinite(gain) && gain > 0.01) choices.push_back({gain, e, which});
  }
  std::sort(choices.begin(), choices.end(), [](const Choice &a, const Choice &b) {
    if (a.gain != b.gain) return a.gain > b.gain;
    return a.edge < b.edge;
  });
  std::vector<unsigned char> blocked(tree.adj.size(), 0);
  int accepted = 0;
  for (const auto &choice : choices) {
    const NniEdge &e = o.nni[choice.edge];
    const int affected[6] = {e.u, e.v, e.a, e.b, e.c, e.d};
    bool conflict = false;
    for (int x : affected) conflict = conflict || blocked[x];
    if (conflict) continue;
    const double old_length = tree_edge_length(tree, e.u, e.v);
    swap_subtrees(tree, e.u, e.v, e.b, choice.which == 1 ? e.c : e.d,
                  std::max(0.005, 0.15 * old_length));
    for (int x : affected) blocked[x] = 1;
    ++accepted;
  }
  return accepted;
}

int apply_branch_scores(Tree &tree, const Orientation &o, const std::vector<double> &scores,
                        bool optimize_pendant) {
  int shorter = 0, longer = 0, pendant_shorter = 0, pendant_longer = 0;
  for (int e = 0; e < static_cast<int>(o.nni.size()); ++e) {
    const auto &x = o.nni[e];
    const double current = tree_edge_length(tree, x.u, x.v);
    if (scores[3 * e + 1] > scores[3 * e] + 0.001 &&
        scores[3 * e + 1] >= scores[3 * e + 2]) {
      set_tree_edge_length(tree, x.u, x.v, current * 0.5); ++shorter;
    } else if (scores[3 * e + 2] > scores[3 * e] + 0.001) {
      set_tree_edge_length(tree, x.u, x.v, std::max(0.005, current * 2.0)); ++longer;
    }
  }
  const int offset = static_cast<int>(o.nni.size());
  if (optimize_pendant && scores.size() >= static_cast<std::size_t>(3) * (offset + o.leaves.size())) {
    for (int z = 0; z < static_cast<int>(o.leaves.size()); ++z) {
      const int leaf = o.leaves[z], parent = o.parent[leaf], e = offset + z;
      const double current = tree_edge_length(tree, leaf, parent);
      if (scores[3 * e + 1] > scores[3 * e] + 0.001 &&
          scores[3 * e + 1] >= scores[3 * e + 2]) {
        set_tree_edge_length(tree, leaf, parent, current * 0.5); ++pendant_shorter;
      } else if (scores[3 * e + 2] > scores[3 * e] + 0.001) {
        set_tree_edge_length(tree, leaf, parent, std::max(0.005, current * 2.0)); ++pendant_longer;
      }
    }
  }
  std::cerr << "CinderTree ML: internal branches shortened=" << shorter
            << ", lengthened=" << longer << "; pendant shortened=" << pendant_shorter
            << ", lengthened=" << pendant_longer << '\n';
  return shorter + longer + pendant_shorter + pendant_longer;
}

void refine_likelihood_cpu(Tree &tree, const Alignment &a, int threads, int max_rounds) {
  const ReversibleModel model = make_model(a, &tree);
  const std::vector<std::uint32_t> obs = encode_observations(a);
  int batch = choose_likelihood_batch(static_cast<int>(tree.adj.size()), a.states, a.sites);
  batch = std::min(batch, 256);
  std::size_t maximum_peak = 0;
  double total_seconds = 0.0;
  auto branch_pass = [&](const char *phase, int pass, bool pendant) {
    Orientation bo = orient_tree(tree);
    MlPlan bp = make_ml_plan(bo, a, obs, model, batch);
    std::vector<double> branch_scores;
    double branch_elapsed = 0.0; std::size_t branch_peak = 0;
    cpu_ml_scores(bp, true, threads, branch_scores, branch_elapsed, branch_peak);
    total_seconds += branch_elapsed; maximum_peak = std::max(maximum_peak, branch_peak);
    const int changed = apply_branch_scores(tree, bo, branch_scores, pendant);
    std::cerr << "CinderTree ML: " << phase << " branch pass=" << pass
              << ", CPU-seconds=" << branch_elapsed << '\n';
    return changed;
  };
  for (int pass = 1; pass <= 2; ++pass) branch_pass("initial", pass, false);
  for (int round = 0; round < max_rounds; ++round) {
    Orientation o = orient_tree(tree);
    MlPlan p = make_ml_plan(o, a, obs, model, batch);
    std::vector<double> scores;
    double elapsed = 0.0; std::size_t peak = 0;
    cpu_ml_scores(p, false, threads, scores, elapsed, peak);
    total_seconds += elapsed; maximum_peak = std::max(maximum_peak, peak);
    double ll_min = std::numeric_limits<double>::infinity(), ll_max = -ll_min;
    for (int e = 0; e < p.edge_count; ++e) {
      ll_min = std::min(ll_min, scores[3 * e]); ll_max = std::max(ll_max, scores[3 * e]);
    }
    const int accepted = apply_nni_scores(tree, o, scores);
    std::cerr << "CinderTree ML: NNI round=" << (round + 1) << ", accepted=" << accepted
              << ", CPU-seconds=" << std::fixed << std::setprecision(3) << elapsed
              << ", edge-LL-spread=" << (ll_max - ll_min) << '\n';
    if (!accepted) break;
    branch_pass("interleaved", round + 1, false);
  }
  for (int pass = 1; pass <= 6; ++pass)
    if (branch_pass("final", pass, true) == 0) break;
  for (int polish = 0; polish < 2; ++polish) {
    Orientation po = orient_tree(tree);
    MlPlan pp = make_ml_plan(po, a, obs, model, batch);
    std::vector<double> polish_scores;
    double polish_elapsed = 0.0; std::size_t polish_peak = 0;
    cpu_ml_scores(pp, false, threads, polish_scores, polish_elapsed, polish_peak);
    total_seconds += polish_elapsed; maximum_peak = std::max(maximum_peak, polish_peak);
    const int accepted = apply_nni_scores(tree, po, polish_scores);
    std::cerr << "CinderTree ML: polish NNI=" << (polish + 1) << ", accepted=" << accepted
              << ", logL=" << (polish_scores.empty() ? 0.0 : polish_scores[0])
              << ", CPU-seconds=" << polish_elapsed << '\n';
    if (!accepted) break;
    branch_pass("polish", polish + 1, true);
  }
  std::cerr << "CinderTree CPU ML: batch-sites=" << batch << ", likelihood-seconds="
            << total_seconds << ", peak-workspace-bytes=" << maximum_peak << '\n';
}

double refine_likelihood_gpu(Tree &tree, const Alignment &a, int max_rounds) {
#ifdef NBB_CUDA
  const ReversibleModel model = make_model(a, &tree);
  const std::vector<std::uint32_t> obs = encode_observations(a);
  const int batch = choose_likelihood_batch(static_cast<int>(tree.adj.size()), a.states, a.sites);
  std::size_t maximum_peak = 0;
  double total_kernels = 0.0;
  double final_log_likelihood = std::numeric_limits<double>::quiet_NaN();
  auto branch_pass = [&](const char *phase, int pass, bool pendant) {
    Orientation bo = orient_tree(tree);
    MlPlan bp = make_ml_plan(bo, a, obs, model, batch);
    std::vector<double> branch_scores(static_cast<std::size_t>(3) * (bp.edge_count + bp.leaf_count));
    char branch_message[512]{}; double branch_elapsed = 0.0; std::size_t branch_peak = 0;
    if (!nbb_cuda_ml_scores(bp, true, branch_scores.data(), &branch_elapsed, &branch_peak,
                            branch_message, sizeof(branch_message)))
      throw std::runtime_error(std::string("CUDA branch likelihood failed: ") + branch_message);
    total_kernels += branch_elapsed; maximum_peak = std::max(maximum_peak, branch_peak);
    const int changed = apply_branch_scores(tree, bo, branch_scores, pendant);
    std::cerr << "CinderTree ML: " << phase << " branch pass=" << pass
              << ", kernel-seconds=" << branch_elapsed << '\n';
    return changed;
  };
  for (int pass = 1; pass <= 2; ++pass) branch_pass("initial", pass, false);
  for (int round = 0; round < max_rounds; ++round) {
    Orientation o = orient_tree(tree);
    MlPlan p = make_ml_plan(o, a, obs, model, batch);
    std::vector<double> scores(static_cast<std::size_t>(3) * p.edge_count);
    char message[512]{}; double elapsed = 0.0; std::size_t peak = 0;
    if (!nbb_cuda_ml_scores(p, false, scores.data(), &elapsed, &peak, message, sizeof(message)))
      throw std::runtime_error(std::string("CUDA likelihood failed: ") + message);
    total_kernels += elapsed; maximum_peak = std::max(maximum_peak, peak);
    double ll_min = std::numeric_limits<double>::infinity();
    double ll_max = -std::numeric_limits<double>::infinity();
    for (int e = 0; e < p.edge_count; ++e) {
      ll_min = std::min(ll_min, scores[3 * e]); ll_max = std::max(ll_max, scores[3 * e]);
    }
    const int accepted = apply_nni_scores(tree, o, scores);
    std::cerr << "CinderTree ML: NNI round=" << (round + 1) << ", accepted=" << accepted
              << ", kernel-seconds=" << std::fixed << std::setprecision(3) << elapsed
              << ", edge-LL-spread=" << (ll_max - ll_min) << '\n';
    if (!accepted) break;
    branch_pass("interleaved", round + 1, false);
  }
  for (int pass = 1; pass <= 6; ++pass)
    if (branch_pass("final", pass, true) == 0) break;
  for (int polish = 0; polish < 2; ++polish) {
    Orientation po = orient_tree(tree);
    MlPlan pp = make_ml_plan(po, a, obs, model, batch);
    std::vector<double> polish_scores(static_cast<std::size_t>(3) * pp.edge_count);
    char polish_message[512]{}; double polish_elapsed = 0.0; std::size_t polish_peak = 0;
    if (!nbb_cuda_ml_scores(pp, false, polish_scores.data(), &polish_elapsed, &polish_peak,
                            polish_message, sizeof(polish_message)))
      throw std::runtime_error(std::string("CUDA polish likelihood failed: ") + polish_message);
    total_kernels += polish_elapsed; maximum_peak = std::max(maximum_peak, polish_peak);
    const int accepted = apply_nni_scores(tree, po, polish_scores);
    std::cerr << "CinderTree ML: polish NNI=" << (polish + 1) << ", accepted=" << accepted
              << ", logL=" << (polish_scores.empty() ? 0.0 : polish_scores[0])
              << ", kernel-seconds=" << polish_elapsed << '\n';
    if (!accepted) { final_log_likelihood = polish_scores.empty() ? 0.0 : polish_scores[0]; break; }
    branch_pass("polish", polish + 1, true);
  }
  if (!std::isfinite(final_log_likelihood)) {
    Orientation eo = orient_tree(tree);
    MlPlan ep = make_ml_plan(eo, a, obs, model, batch);
    std::vector<double> evaluation_scores(static_cast<std::size_t>(3) * ep.edge_count);
    char evaluation_message[512]{}; double evaluation_elapsed = 0.0; std::size_t evaluation_peak = 0;
    if (!nbb_cuda_ml_scores(ep, false, evaluation_scores.data(), &evaluation_elapsed, &evaluation_peak,
                            evaluation_message, sizeof(evaluation_message)))
      throw std::runtime_error(std::string("CUDA final likelihood failed: ") + evaluation_message);
    total_kernels += evaluation_elapsed; maximum_peak = std::max(maximum_peak, evaluation_peak);
    final_log_likelihood = evaluation_scores.empty() ? 0.0 : evaluation_scores[0];
  }
  std::cerr << "CinderTree CUDA ML: batch-sites=" << batch
            << ", pruning+NNI-kernel-seconds=" << total_kernels
            << ", peak-device-bytes=" << maximum_peak
            << ", final-logL=" << final_log_likelihood << '\n';
  return final_log_likelihood;
#else
  (void)tree; (void)a; (void)max_rounds;
  throw std::runtime_error("CUDA support was not compiled");
#endif
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--cuda-check") {
#ifdef NBB_CUDA
      char message[512]{};
      if (nbb_cuda_check(message, sizeof(message))) return 0;
      std::cerr << message << '\n'; return 1;
#else
      return 1;
#endif
    }
    if (argc != 4) {
      std::cerr << "usage: " << argv[0] << " <msa.fasta> <out.nwk> <threads>\n";
      return 2;
    }
    char *end = nullptr;
    errno = 0;
    long parsed_threads = std::strtol(argv[3], &end, 10);
    if (errno || !end || *end || parsed_threads < 1 || parsed_threads > 4096)
      throw std::runtime_error("threads must be a positive integer");
    const int threads = static_cast<int>(parsed_threads);
    const auto all_start = Clock::now();
    Alignment alignment = read_fasta(argv[1]);
    PackedAlignment packed = pack_alignment(alignment);
    const char *mode_env = std::getenv("NBB_DEVICE");
    const std::string mode = mode_env ? mode_env : "auto";
    const bool use_gpu = (mode == "gpu") || (mode == "auto"
#ifdef NBB_CUDA
      && [] { char m[64]{}; return nbb_cuda_check(m, sizeof(m)); }()
#else
      && false
#endif
    );
    std::cerr << "CinderTree: " << alignment.taxa << " taxa x " << alignment.sites
              << " sites, " << (alignment.states == 4 ? "DNA" : "protein")
              << ", backend=" << (use_gpu ? "CUDA" : "CPU") << '\n';
    const auto nj_start = Clock::now();
    double gamma_alpha = 0.68;
    if (const char *alpha_env = std::getenv("NBB_GAMMA_ALPHA")) {
      char *alpha_end = nullptr;
      const double candidate = std::strtod(alpha_env, &alpha_end);
      if (alpha_end && !*alpha_end && candidate >= 0.05 && candidate <= 100.0)
        gamma_alpha = candidate;
    }
    Tree tree = use_gpu
      ? gpu_neighbor_joining(packed, alignment, gamma_alpha)
      : cpu_neighbor_joining(packed, alignment, threads, gamma_alpha,
                             alignment.taxa > 2500);
    std::cerr << "CinderTree: starting-tree seconds=" << std::fixed << std::setprecision(3)
              << seconds_since(nj_start) << '\n';
    if (alignment.taxa > 3) {
      int rounds = alignment.taxa > 5000 ? (use_gpu ? 5 : 1)
                 : (alignment.taxa > 2000 ? (use_gpu ? 6 : 2) : 8);
      if (const char *round_env = std::getenv("NBB_ML_ROUNDS")) {
        char *round_end = nullptr;
        const long candidate = std::strtol(round_env, &round_end, 10);
        if (round_end && !*round_end && candidate >= 0 && candidate <= 20)
          rounds = static_cast<int>(candidate);
      }
      if (rounds > 0) {
        if (use_gpu) {
          double best_log_likelihood = refine_likelihood_gpu(tree, alignment, rounds);
          int starts = 2;
          if (const char *starts_env = std::getenv("NBB_STARTS")) {
            char *starts_end = nullptr;
            const long candidate = std::strtol(starts_env, &starts_end, 10);
            if (starts_end && !*starts_end && candidate >= 1 && candidate <= 3)
              starts = static_cast<int>(candidate);
          }
          for (int start = 1; start < starts; ++start) {
            double alternative_alpha;
            if (start == 1) alternative_alpha = gamma_alpha < 0.9 ? 1.5 : 0.45;
            else alternative_alpha = 0.35;
            std::cerr << "CinderTree ML: starting replicate=" << (start + 1)
                      << ", distance-alpha=" << alternative_alpha << '\n';
            Tree alternative = gpu_neighbor_joining(packed, alignment, alternative_alpha);
            const double alternative_log_likelihood =
              refine_likelihood_gpu(alternative, alignment, rounds);
            if (alternative_log_likelihood > best_log_likelihood) {
              tree = std::move(alternative);
              best_log_likelihood = alternative_log_likelihood;
              std::cerr << "CinderTree ML: replicate " << (start + 1) << " selected\n";
            } else {
              std::cerr << "CinderTree ML: replicate " << (start + 1) << " rejected\n";
            }
          }
        } else refine_likelihood_cpu(tree, alignment, threads, rounds);
      }
    }
    write_tree(argv[2], tree, alignment);
    std::cerr << "CinderTree: total seconds=" << seconds_since(all_start) << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CinderTree error: " << e.what() << '\n';
    return 1;
  }
}
