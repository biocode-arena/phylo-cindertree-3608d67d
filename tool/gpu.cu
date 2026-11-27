#include "kernel_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void put_message(char *dst, int cap, const std::string &s) {
  if (!dst || cap <= 0) return;
  std::snprintf(dst, static_cast<std::size_t>(cap), "%s", s.c_str());
}

bool cuda_ok(cudaError_t e, const char *where, char *message, int cap) {
  if (e == cudaSuccess) return true;
  put_message(message, cap, std::string(where) + ": " + cudaGetErrorString(e));
  return false;
}

__global__ void runtime_probe(int *value) {
  if (threadIdx.x == 0) *value = 0x43494e44;
}

__global__ void pair_distances(const unsigned long long *__restrict__ bits,
                               int n, int words, int states, float alpha,
                               float *__restrict__ d) {
  const int i = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
  const int j = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
  if (i >= n || j >= n || i >= j) return;
  unsigned long long valid_count = 0, mismatch = 0, ti_count = 0, tv_count = 0;
  for (int w = 0; w < words; ++w) {
    const std::size_t base = static_cast<std::size_t>(w) * n;
    const unsigned long long valid = bits[base + i] & bits[base + j];
    valid_count += __popcll(valid);
    if (states == 4) {
      const std::size_t p0 = (static_cast<std::size_t>(words) + w) * n;
      const std::size_t p1 = (static_cast<std::size_t>(2 * words) + w) * n;
      const unsigned long long x0 = bits[p0 + i] ^ bits[p0 + j];
      const unsigned long long x1 = bits[p1 + i] ^ bits[p1 + j];
      tv_count += __popcll(valid & x0);
      ti_count += __popcll(valid & ~x0 & x1);
    } else {
      unsigned long long different = 0;
#pragma unroll
      for (int b = 0; b < 5; ++b) {
        const std::size_t bp = (static_cast<std::size_t>(b + 1) * words + w) * n;
        different |= bits[bp + i] ^ bits[bp + j];
      }
      mismatch += __popcll(valid & different);
    }
  }
  float dist = 5.0f;
  if (valid_count >= 4) {
    if (states == 4) {
      const float inv = 1.0f / static_cast<float>(valid_count);
      const float p = static_cast<float>(ti_count) * inv;
      const float q = static_cast<float>(tv_count) * inv;
      const float x = 1.0f - 2.0f * p - q;
      const float y = 1.0f - 2.0f * q;
      if (x > 1e-6f && y > 1e-6f) {
        dist = 0.5f * alpha * (powf(x, -1.0f / alpha) - 1.0f)
             + 0.25f * alpha * (powf(y, -1.0f / alpha) - 1.0f);
      }
    } else {
      const float mismatch_fraction = static_cast<float>(mismatch) / static_cast<float>(valid_count);
      const float remaining = 1.0f - (20.0f / 19.0f) * mismatch_fraction;
      if (remaining > 1e-4f)
        dist = (19.0f / 20.0f) * alpha * (powf(remaining, -1.0f / alpha) - 1.0f);
    }
  }
  dist = fminf(5.0f, fmaxf(1e-7f, dist));
  d[static_cast<std::size_t>(i) * n + j] = dist;
  d[static_cast<std::size_t>(j) * n + i] = dist;
}

__global__ void initial_rows(const float *__restrict__ d, int n,
                             double *__restrict__ rows) {
  const int i = static_cast<int>(blockIdx.x);
  double sum = 0.0;
  for (int j = static_cast<int>(threadIdx.x); j < n; j += static_cast<int>(blockDim.x))
    sum += d[static_cast<std::size_t>(i) * n + j];
  __shared__ double scratch[256];
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (int delta = 128; delta; delta >>= 1) {
    if (threadIdx.x < delta) scratch[threadIdx.x] += scratch[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) rows[i] = scratch[0];
}

struct Candidate {
  double q;
  int pa;
  int pb;
};

__device__ bool candidate_better(const Candidate &a, const Candidate &b) {
  return a.q < b.q || (a.q == b.q && (a.pa < b.pa || (a.pa == b.pa && a.pb < b.pb)));
}

__global__ void select_pairs(const float *__restrict__ d,
                             const double *__restrict__ rows,
                             const int *__restrict__ active,
                             int n, int k, Candidate *__restrict__ block_best) {
  const unsigned long long total = static_cast<unsigned long long>(k) * k;
  const unsigned long long first = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  Candidate mine{1.0e300, 0x7fffffff, 0x7fffffff};
  for (unsigned long long z = first; z < total; z += stride) {
    const int pa = static_cast<int>(z / k);
    const int pb = static_cast<int>(z - static_cast<unsigned long long>(pa) * k);
    if (pa >= pb) continue;
    const int a = active[pa], b = active[pb];
    const double q = (k - 2.0) * static_cast<double>(d[static_cast<std::size_t>(a) * n + b])
                   - rows[a] - rows[b];
    Candidate x{q, pa, pb};
    if (candidate_better(x, mine)) mine = x;
  }
  __shared__ Candidate scratch[256];
  scratch[threadIdx.x] = mine;
  __syncthreads();
  for (int delta = 128; delta; delta >>= 1) {
    if (threadIdx.x < delta && candidate_better(scratch[threadIdx.x + delta], scratch[threadIdx.x]))
      scratch[threadIdx.x] = scratch[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) block_best[blockIdx.x] = scratch[0];
}

struct Selected {
  int pa, pb, a, b;
  double d, ra, rb;
};

__global__ void finish_selection(const Candidate *__restrict__ candidates,
                                 int blocks, const int *__restrict__ active,
                                 const float *__restrict__ d,
                                 const double *__restrict__ rows,
                                 int n, Selected *__restrict__ selected) {
  Candidate mine{1.0e300, 0x7fffffff, 0x7fffffff};
  for (int z = static_cast<int>(threadIdx.x); z < blocks; z += static_cast<int>(blockDim.x)) {
    if (candidate_better(candidates[z], mine)) mine = candidates[z];
  }
  __shared__ Candidate scratch[256];
  scratch[threadIdx.x] = mine;
  __syncthreads();
  for (int delta = 128; delta; delta >>= 1) {
    if (threadIdx.x < delta && candidate_better(scratch[threadIdx.x + delta], scratch[threadIdx.x]))
      scratch[threadIdx.x] = scratch[threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const Candidate win = scratch[0];
    const int a = active[win.pa], b = active[win.pb];
    selected->pa = win.pa; selected->pb = win.pb;
    selected->a = a; selected->b = b;
    selected->d = d[static_cast<std::size_t>(a) * n + b];
    selected->ra = rows[a]; selected->rb = rows[b];
  }
}

__global__ void merge_pair(float *__restrict__ d, double *__restrict__ rows,
                           int *__restrict__ active, int n, int k,
                           int a, int b, float dab) {
  const int pos = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos < k) {
    const int x = active[pos];
    if (x != a && x != b) {
      const float old_a = d[static_cast<std::size_t>(a) * n + x];
      const float old_b = d[static_cast<std::size_t>(b) * n + x];
      const float dn = fmaxf(0.0f, 0.5f * (old_a + old_b - dab));
      d[static_cast<std::size_t>(a) * n + x] = dn;
      d[static_cast<std::size_t>(x) * n + a] = dn;
      rows[x] += static_cast<double>(dn) - old_a - old_b;
      atomicAdd(rows + a, static_cast<double>(dn));
    }
  }
}

__global__ void remove_active_slot(int *__restrict__ active, int k, int pb) {
  if (threadIdx.x == 0) active[pb] = active[k - 1];
}

__global__ void gather_final(const float *__restrict__ d, const int *__restrict__ active,
                             int n, float *__restrict__ values, int *__restrict__ slots) {
  if (threadIdx.x < 3) slots[threadIdx.x] = active[threadIdx.x];
  if (threadIdx.x == 0) {
    values[0] = d[static_cast<std::size_t>(active[0]) * n + active[1]];
    values[1] = d[static_cast<std::size_t>(active[0]) * n + active[2]];
    values[2] = d[static_cast<std::size_t>(active[1]) * n + active[2]];
  }
}

__global__ void make_transition_matrices(const double *__restrict__ lengths,
                                         const double *__restrict__ pi,
                                         const double *__restrict__ eval,
                                         const double *__restrict__ evec,
                                         const double *__restrict__ rates,
                                         int nodes, int cats, int states,
                                         double low_factor, double low_floor,
                                         float *__restrict__ current,
                                         float *__restrict__ low,
                                         float *__restrict__ high) {
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int i = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  int nc = static_cast<int>(blockIdx.z);
  if (i >= states || j >= states) return;
  for (; nc < nodes * cats; nc += static_cast<int>(gridDim.z)) {
    const int node = nc / cats, cat = nc - node * cats;
    const double base_t = fmax(1e-7, lengths[node]) * rates[cat];
    const double times[3] = {base_t, fmax(low_floor, lengths[node] * low_factor) * rates[cat],
                             fmin(8.0, fmax(0.005, lengths[node] * 2.0)) * rates[cat]};
    float values[3];
#pragma unroll
    for (int v = 0; v < 3; ++v) {
      double x = 0.0;
      for (int k = 0; k < states; ++k)
        x += evec[i * states + k] * evec[j * states + k] * exp(eval[k] * times[v]);
      x *= sqrt(pi[j] / pi[i]);
      values[v] = static_cast<float>(fmax(0.0, x));
    }
    const std::size_t at = ((static_cast<std::size_t>(node) * cats + cat) * states + i) * states + j;
    current[at] = values[0]; low[at] = values[1]; high[at] = values[2];
  }
}

__device__ __forceinline__ std::size_t message_at(int slot, int cat, int state,
                                                  int site, int cats, int states,
                                                  int batch) {
  return (((static_cast<std::size_t>(slot) * cats + cat) * states + state) * batch + site);
}

__device__ __forceinline__ std::size_t scale_at(int slot, int cat, int site,
                                                int cats, int batch) {
  return ((static_cast<std::size_t>(slot) * cats + cat) * batch + site);
}

__global__ void leaf_messages(const int *__restrict__ leaves, int leaf_count,
                              const unsigned int *__restrict__ observations,
                              const float *__restrict__ trans,
                              int taxa, int site_start, int site_count,
                              int states, int cats, int batch,
                              float *__restrict__ messages,
                              float *__restrict__ scales) {
  const int site = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int z = static_cast<int>(blockIdx.y);
  if (site >= site_count || z >= leaf_count) return;
  const int node = leaves[z];
  const unsigned int mask = observations[static_cast<std::size_t>(site_start + site) * taxa + node];
  for (int c = 0; c < cats; ++c) {
    float values[20], norm = 0.0f;
    for (int i = 0; i < states; ++i) {
      float x = 0.0f;
      const std::size_t pbase = ((static_cast<std::size_t>(node) * cats + c) * states + i) * states;
      for (int j = 0; j < states; ++j) if (mask & (1u << j)) x += trans[pbase + j];
      values[i] = x; norm = fmaxf(norm, x);
    }
    norm = fmaxf(norm, 1e-30f);
    for (int i = 0; i < states; ++i)
      messages[message_at(node, c, i, site, cats, states, batch)] = values[i] / norm;
    scales[scale_at(node, c, site, cats, batch)] = logf(norm);
  }
}

__global__ void combine_messages(const int *__restrict__ node_list, int count,
                                 const int *__restrict__ ref1,
                                 const int *__restrict__ ref2,
                                 const float *__restrict__ trans,
                                 int output_offset, int site_count,
                                 int states, int cats, int batch,
                                 float *__restrict__ messages,
                                 float *__restrict__ scales) {
  const int site = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int z = static_cast<int>(blockIdx.y);
  if (site >= site_count || z >= count) return;
  const int node = node_list[z], a = ref1[node], b = ref2[node];
  const int out_slot = output_offset + node;
  for (int c = 0; c < cats; ++c) {
    float values[20], norm = 0.0f;
    for (int i = 0; i < states; ++i) {
      float x = 0.0f;
      const std::size_t pbase = ((static_cast<std::size_t>(node) * cats + c) * states + i) * states;
      for (int j = 0; j < states; ++j) {
        const float left = messages[message_at(a, c, j, site, cats, states, batch)];
        const float right = messages[message_at(b, c, j, site, cats, states, batch)];
        x += trans[pbase + j] * left * right;
      }
      values[i] = x; norm = fmaxf(norm, x);
    }
    norm = fmaxf(norm, 1e-30f);
    for (int i = 0; i < states; ++i)
      messages[message_at(out_slot, c, i, site, cats, states, batch)] = values[i] / norm;
    scales[scale_at(out_slot, c, site, cats, batch)] =
      scales[scale_at(a, c, site, cats, batch)] +
      scales[scale_at(b, c, site, cats, batch)] + logf(norm);
  }
}

__device__ __forceinline__ float quartet_raw(const float v[4][20], int states,
                                             const double *__restrict__ pi,
                                             const float *__restrict__ matrix,
                                             int xa, int xb, int ya, int yb) {
  float total = 0.0f;
  for (int i = 0; i < states; ++i) {
    const float left = v[xa][i] * v[xb][i] * static_cast<float>(pi[i]);
    float right = 0.0f;
    for (int j = 0; j < states; ++j)
      right += matrix[i * states + j] * v[ya][j] * v[yb][j];
    total += left * right;
  }
  return fmaxf(total, 1e-30f);
}

__global__ void score_internal_edges(const int *__restrict__ edge_nodes,
                                     const int *__restrict__ components,
                                     int edge_count, const float *__restrict__ current,
                                     const float *__restrict__ low,
                                     const float *__restrict__ high,
                                     const double *__restrict__ pi,
                                     const float *__restrict__ messages,
                                     const float *__restrict__ scales,
                                     int site_count, int states, int cats, int batch,
                                     bool branch_mode, double *__restrict__ scores) {
  const int edge = static_cast<int>(blockIdx.x);
  if (edge >= edge_count) return;
  const int node = edge_nodes[edge];
  const int refs[4] = {components[4 * edge], components[4 * edge + 1],
                       components[4 * edge + 2], components[4 * edge + 3]};
  double mine[3] = {0.0, 0.0, 0.0};
  for (int site = static_cast<int>(threadIdx.x); site < site_count; site += static_cast<int>(blockDim.x)) {
    float cat_scale[4];
    float max_scale = -1.0e30f;
    for (int c = 0; c < cats; ++c) {
      float x = 0.0f;
      for (int q = 0; q < 4; ++q) x += scales[scale_at(refs[q], c, site, cats, batch)];
      cat_scale[c] = x; max_scale = fmaxf(max_scale, x);
    }
    float mixture[3] = {0.0f, 0.0f, 0.0f};
    for (int c = 0; c < cats; ++c) {
      float v[4][20];
      for (int q = 0; q < 4; ++q)
        for (int s = 0; s < states; ++s)
          v[q][s] = messages[message_at(refs[q], c, s, site, cats, states, batch)];
      const std::size_t pbase = (static_cast<std::size_t>(node) * cats + c) * states * states;
      const float weight = expf(cat_scale[c] - max_scale);
      mixture[0] += weight * quartet_raw(v, states, pi, current + pbase, 0, 1, 2, 3);
      if (branch_mode) {
        mixture[1] += weight * quartet_raw(v, states, pi, low + pbase, 0, 1, 2, 3);
        mixture[2] += weight * quartet_raw(v, states, pi, high + pbase, 0, 1, 2, 3);
      } else {
        mixture[1] += weight * quartet_raw(v, states, pi, low + pbase, 0, 2, 1, 3);
        mixture[2] += weight * quartet_raw(v, states, pi, low + pbase, 0, 3, 1, 2);
      }
    }
    for (int q = 0; q < 3; ++q)
      mine[q] += static_cast<double>(logf(fmaxf(mixture[q] / cats, 1e-30f)) + max_scale);
  }
  __shared__ double reduce[3][128];
  for (int q = 0; q < 3; ++q) reduce[q][threadIdx.x] = mine[q];
  __syncthreads();
  for (int delta = 64; delta; delta >>= 1) {
    if (threadIdx.x < delta)
      for (int q = 0; q < 3; ++q) reduce[q][threadIdx.x] += reduce[q][threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int q = 0; q < 3; ++q) atomicAdd(scores + 3 * edge + q, reduce[q][0]);
}

__device__ __forceinline__ float pendant_raw(unsigned int mask, int states,
                                             const double *__restrict__ pi,
                                             const float *__restrict__ matrix,
                                             const float left[20],
                                             const float right[20]) {
  float total = 0.0f;
  for (int j = 0; j < states; ++j) {
    float observed = 0.0f;
    for (int i = 0; i < states; ++i) if (mask & (1u << i))
      observed += matrix[j * states + i];
    total += static_cast<float>(pi[j]) * left[j] * right[j] * observed;
  }
  return fmaxf(total, 1e-30f);
}

__global__ void score_pendant_edges(const int *__restrict__ leaves, int leaf_count,
                                    const int *__restrict__ down_ref1,
                                    const int *__restrict__ down_ref2,
                                    const unsigned int *__restrict__ observations,
                                    int taxa, int site_start,
                                    const float *__restrict__ current,
                                    const float *__restrict__ low,
                                    const float *__restrict__ high,
                                    const double *__restrict__ pi,
                                    const float *__restrict__ messages,
                                    const float *__restrict__ scales,
                                    int site_count, int states, int cats, int batch,
                                    int score_offset, double *__restrict__ scores) {
  const int edge = static_cast<int>(blockIdx.x);
  if (edge >= leaf_count) return;
  const int node = leaves[edge], a = down_ref1[node], b = down_ref2[node];
  double mine[3] = {0.0, 0.0, 0.0};
  for (int site = static_cast<int>(threadIdx.x); site < site_count; site += static_cast<int>(blockDim.x)) {
    float cat_scale[4], max_scale = -1.0e30f;
    for (int c = 0; c < cats; ++c) {
      const float x = scales[scale_at(a, c, site, cats, batch)] +
                      scales[scale_at(b, c, site, cats, batch)];
      cat_scale[c] = x; max_scale = fmaxf(max_scale, x);
    }
    float mixture[3] = {0.0f, 0.0f, 0.0f};
    const unsigned int mask = observations[static_cast<std::size_t>(site_start + site) * taxa + node];
    for (int c = 0; c < cats; ++c) {
      float left[20], right[20];
      for (int s = 0; s < states; ++s) {
        left[s] = messages[message_at(a, c, s, site, cats, states, batch)];
        right[s] = messages[message_at(b, c, s, site, cats, states, batch)];
      }
      const std::size_t pb = (static_cast<std::size_t>(node) * cats + c) * states * states;
      const float weight = expf(cat_scale[c] - max_scale);
      mixture[0] += weight * pendant_raw(mask, states, pi, current + pb, left, right);
      mixture[1] += weight * pendant_raw(mask, states, pi, low + pb, left, right);
      mixture[2] += weight * pendant_raw(mask, states, pi, high + pb, left, right);
    }
    for (int q = 0; q < 3; ++q)
      mine[q] += static_cast<double>(logf(fmaxf(mixture[q] / cats, 1e-30f)) + max_scale);
  }
  __shared__ double reduce[3][128];
  for (int q = 0; q < 3; ++q) reduce[q][threadIdx.x] = mine[q];
  __syncthreads();
  for (int delta = 64; delta; delta >>= 1) {
    if (threadIdx.x < delta)
      for (int q = 0; q < 3; ++q) reduce[q][threadIdx.x] += reduce[q][threadIdx.x + delta];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int q = 0; q < 3; ++q)
      atomicAdd(scores + static_cast<std::size_t>(3) * (score_offset + edge) + q, reduce[q][0]);
}

}  // namespace

bool nbb_cuda_check(char *message, int message_capacity) {
  int count = 0;
  if (!cuda_ok(cudaGetDeviceCount(&count), "cudaGetDeviceCount", message, message_capacity)) return false;
  if (count < 1) { put_message(message, message_capacity, "no CUDA device is visible"); return false; }
  if (!cuda_ok(cudaSetDevice(0), "cudaSetDevice(0)", message, message_capacity)) return false;
  int *probe = nullptr;
  if (!cuda_ok(cudaMalloc(&probe, sizeof(int)), "cudaMalloc probe", message, message_capacity)) return false;
  runtime_probe<<<1, 1>>>(probe);
  const cudaError_t launch = cudaGetLastError();
  const cudaError_t sync = launch == cudaSuccess ? cudaDeviceSynchronize() : launch;
  cudaFree(probe);
  return cuda_ok(sync, "CUDA probe kernel", message, message_capacity);
}

bool nbb_cuda_neighbor_joining(const std::uint64_t *host_bits, int n, int words,
                               int states, double gamma_alpha,
                               NjResultBuffers &out, char *message, int message_capacity) {
  using U64 = unsigned long long;
  U64 *bits = nullptr;
  float *d = nullptr;
  double *rows = nullptr;
  int *active = nullptr;
  Candidate *candidates = nullptr;
  Selected *selected = nullptr;
  float *final_values = nullptr;
  int *final_slots = nullptr;
  auto cleanup = [&] {
    cudaFree(bits); cudaFree(d); cudaFree(rows); cudaFree(active);
    cudaFree(candidates); cudaFree(selected); cudaFree(final_values); cudaFree(final_slots);
  };
  if (n < 3 || (states != 4 && states != 20)) {
    put_message(message, message_capacity, "invalid dimensions"); return false;
  }
  const int planes = states == 4 ? 3 : 6;
  const std::size_t bit_bytes = static_cast<std::size_t>(planes) * words * n * sizeof(U64);
  const std::size_t matrix_bytes = static_cast<std::size_t>(n) * n * sizeof(float);
  constexpr std::size_t max_matrix_bytes = std::size_t{2} << 30;  // bounded well below 28 GiB
  if (matrix_bytes > max_matrix_bytes) {
    put_message(message, message_capacity, "taxon distance matrix exceeds the 2 GiB GPU bound"); return false;
  }
  const int max_blocks = 4096;
#define CUDA_TRY(call) do { if (!cuda_ok((call), #call, message, message_capacity)) { cleanup(); return false; } } while (0)
  CUDA_TRY(cudaMalloc(&bits, bit_bytes));
  CUDA_TRY(cudaMalloc(&d, matrix_bytes));
  CUDA_TRY(cudaMalloc(&rows, static_cast<std::size_t>(n) * sizeof(double)));
  CUDA_TRY(cudaMalloc(&active, static_cast<std::size_t>(n) * sizeof(int)));
  CUDA_TRY(cudaMalloc(&candidates, static_cast<std::size_t>(max_blocks) * sizeof(Candidate)));
  CUDA_TRY(cudaMalloc(&selected, sizeof(Selected)));
  CUDA_TRY(cudaMalloc(&final_values, 3 * sizeof(float)));
  CUDA_TRY(cudaMalloc(&final_slots, 3 * sizeof(int)));
  CUDA_TRY(cudaMemcpy(bits, host_bits, bit_bytes, cudaMemcpyHostToDevice));
  std::vector<int> host_active(n), slot_node(n);
  for (int i = 0; i < n; ++i) host_active[i] = slot_node[i] = i;
  CUDA_TRY(cudaMemcpy(active, host_active.data(), static_cast<std::size_t>(n) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_TRY(cudaMemset(d, 0, matrix_bytes));

  const auto distance_start = Clock::now();
  const dim3 block(16, 16);
  const dim3 grid((n + 15) / 16, (n + 15) / 16);
  pair_distances<<<grid, block>>>(bits, n, words, states, static_cast<float>(gamma_alpha), d);
  CUDA_TRY(cudaGetLastError());
  initial_rows<<<n, 256>>>(d, n, rows);
  CUDA_TRY(cudaGetLastError());
  CUDA_TRY(cudaDeviceSynchronize());
  const double distance_seconds = std::chrono::duration<double>(Clock::now() - distance_start).count();

  const auto nj_start = Clock::now();
  for (int k = n, step = 0; k > 3; --k, ++step) {
    const unsigned long long pairs = static_cast<unsigned long long>(k) * k;
    const int blocks = std::min(max_blocks, std::max(1, static_cast<int>((pairs + 2047) / 2048)));
    select_pairs<<<blocks, 256>>>(d, rows, active, n, k, candidates);
    finish_selection<<<1, 256>>>(candidates, blocks, active, d, rows, n, selected);
    CUDA_TRY(cudaGetLastError());
    Selected s{};
    CUDA_TRY(cudaMemcpy(&s, selected, sizeof(s), cudaMemcpyDeviceToHost));
    if (!(s.pa >= 0 && s.pb > s.pa && s.pb < k && std::isfinite(s.d))) {
      put_message(message, message_capacity, "invalid NJ selection returned by GPU"); cleanup(); return false;
    }
    double limb_a = 0.5 * s.d + (s.ra - s.rb) / (2.0 * (k - 2));
    double limb_b = s.d - limb_a;
    out.child_a[step] = slot_node[s.a]; out.child_b[step] = slot_node[s.b];
    out.length_a[step] = std::clamp(limb_a, 1e-6, 8.0);
    out.length_b[step] = std::clamp(limb_b, 1e-6, 8.0);
    slot_node[s.a] = n + step;
    CUDA_TRY(cudaMemset(rows + s.a, 0, sizeof(double)));
    merge_pair<<<(k + 255) / 256, 256>>>(d, rows, active, n, k, s.a, s.b,
                                         static_cast<float>(s.d));
    remove_active_slot<<<1, 1>>>(active, k, s.pb);
    CUDA_TRY(cudaGetLastError());
  }
  gather_final<<<1, 32>>>(d, active, n, final_values, final_slots);
  float fv[3]{}; int fs[3]{};
  CUDA_TRY(cudaMemcpy(fv, final_values, sizeof(fv), cudaMemcpyDeviceToHost));
  CUDA_TRY(cudaMemcpy(fs, final_slots, sizeof(fs), cudaMemcpyDeviceToHost));
  const double nj_seconds = std::chrono::duration<double>(Clock::now() - nj_start).count();
  for (int q = 0; q < 3; ++q) out.final_nodes[q] = slot_node[fs[q]];
  out.final_lengths[0] = std::clamp(0.5 * (fv[0] + fv[1] - fv[2]), 1e-6, 8.0);
  out.final_lengths[1] = std::clamp(static_cast<double>(fv[0]) - out.final_lengths[0], 1e-6, 8.0);
  out.final_lengths[2] = std::clamp(static_cast<double>(fv[1]) - out.final_lengths[0], 1e-6, 8.0);
  std::fprintf(stderr, "CinderTree CUDA: distance-kernel seconds=%.3f, exact-NJ-kernels seconds=%.3f, peak-device-bytes=%zu\n",
               distance_seconds, nj_seconds,
               bit_bytes + matrix_bytes + static_cast<std::size_t>(n) * (sizeof(double) + sizeof(int))
                 + static_cast<std::size_t>(max_blocks) * sizeof(Candidate) + sizeof(Selected) + 24);
  cleanup();
  return true;
#undef CUDA_TRY
}

bool nbb_cuda_ml_scores(const MlPlan &p, bool branch_mode,
                        double *host_scores, double *kernel_seconds,
                        std::size_t *peak_device_bytes,
                        char *message, int message_capacity) {
  unsigned int *obs = nullptr;
  int *leaves = nullptr, *up_nodes = nullptr, *down_nodes = nullptr;
  int *up_ref1 = nullptr, *up_ref2 = nullptr, *down_ref1 = nullptr, *down_ref2 = nullptr;
  int *edge_nodes = nullptr, *components = nullptr;
  double *lengths = nullptr, *pi = nullptr, *eval = nullptr, *evec = nullptr, *rates = nullptr;
  float *trans0 = nullptr, *trans1 = nullptr, *trans2 = nullptr;
  float *messages = nullptr, *scales = nullptr;
  double *scores = nullptr;
  auto cleanup = [&] {
    cudaFree(obs); cudaFree(leaves); cudaFree(up_nodes); cudaFree(down_nodes);
    cudaFree(up_ref1); cudaFree(up_ref2); cudaFree(down_ref1); cudaFree(down_ref2);
    cudaFree(edge_nodes); cudaFree(components);
    cudaFree(lengths); cudaFree(pi); cudaFree(eval); cudaFree(evec); cudaFree(rates);
    cudaFree(trans0); cudaFree(trans1); cudaFree(trans2);
    cudaFree(messages); cudaFree(scales); cudaFree(scores);
  };
  if (p.states < 2 || p.states > 20 || p.categories < 1 || p.categories > 4 ||
      p.nodes < p.taxa || p.sites < 1 || p.edge_count < 0) {
    put_message(message, message_capacity, "invalid likelihood plan"); return false;
  }
  const int batch = std::max(1, std::min(p.batch_sites, p.sites));
  const std::size_t obs_bytes = static_cast<std::size_t>(p.taxa) * p.sites * sizeof(unsigned int);
  const std::size_t node_int_bytes = static_cast<std::size_t>(p.nodes) * sizeof(int);
  const std::size_t matrix_count = static_cast<std::size_t>(p.nodes) * p.categories * p.states * p.states;
  const std::size_t matrix_bytes = matrix_count * sizeof(float);
  const std::size_t message_count = static_cast<std::size_t>(2) * p.nodes * p.categories * p.states * batch;
  const std::size_t message_bytes = message_count * sizeof(float);
  const std::size_t scale_bytes = static_cast<std::size_t>(2) * p.nodes * p.categories * batch * sizeof(float);
  const int score_edge_count = p.edge_count + (branch_mode ? p.leaf_count : 0);
  const std::size_t score_bytes = static_cast<std::size_t>(3) * score_edge_count * sizeof(double);
  const std::size_t estimated_peak = obs_bytes + 3 * matrix_bytes + message_bytes + scale_bytes +
    7 * node_int_bytes + static_cast<std::size_t>(p.leaf_count + p.nodes * 2 + p.edge_count * 5) * sizeof(int) +
    static_cast<std::size_t>(p.nodes + p.states * p.states + p.states * 3 + p.categories) * sizeof(double) + score_bytes;
  constexpr std::size_t hard_bound = std::size_t{12} << 30;
  if (estimated_peak > hard_bound) {
    put_message(message, message_capacity, "likelihood batch exceeds the 12 GiB GPU bound"); return false;
  }
#define ML_TRY(call) do { if (!cuda_ok((call), #call, message, message_capacity)) { cleanup(); return false; } } while (0)
  ML_TRY(cudaMalloc(&obs, obs_bytes));
  ML_TRY(cudaMalloc(&leaves, static_cast<std::size_t>(p.leaf_count) * sizeof(int)));
  ML_TRY(cudaMalloc(&up_nodes, static_cast<std::size_t>(p.nodes) * sizeof(int)));
  ML_TRY(cudaMalloc(&down_nodes, static_cast<std::size_t>(p.nodes) * sizeof(int)));
  ML_TRY(cudaMalloc(&up_ref1, node_int_bytes)); ML_TRY(cudaMalloc(&up_ref2, node_int_bytes));
  ML_TRY(cudaMalloc(&down_ref1, node_int_bytes)); ML_TRY(cudaMalloc(&down_ref2, node_int_bytes));
  ML_TRY(cudaMalloc(&edge_nodes, static_cast<std::size_t>(p.edge_count) * sizeof(int)));
  ML_TRY(cudaMalloc(&components, static_cast<std::size_t>(4) * p.edge_count * sizeof(int)));
  ML_TRY(cudaMalloc(&lengths, static_cast<std::size_t>(p.nodes) * sizeof(double)));
  ML_TRY(cudaMalloc(&pi, static_cast<std::size_t>(p.states) * sizeof(double)));
  ML_TRY(cudaMalloc(&eval, static_cast<std::size_t>(p.states) * sizeof(double)));
  ML_TRY(cudaMalloc(&evec, static_cast<std::size_t>(p.states) * p.states * sizeof(double)));
  ML_TRY(cudaMalloc(&rates, static_cast<std::size_t>(p.categories) * sizeof(double)));
  ML_TRY(cudaMalloc(&trans0, matrix_bytes)); ML_TRY(cudaMalloc(&trans1, matrix_bytes));
  ML_TRY(cudaMalloc(&trans2, matrix_bytes));
  ML_TRY(cudaMalloc(&messages, message_bytes)); ML_TRY(cudaMalloc(&scales, scale_bytes));
  ML_TRY(cudaMalloc(&scores, std::max<std::size_t>(score_bytes, sizeof(double))));
  ML_TRY(cudaMemcpy(obs, p.observations, obs_bytes, cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(leaves, p.leaves, static_cast<std::size_t>(p.leaf_count) * sizeof(int), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(up_nodes, p.up_nodes, static_cast<std::size_t>(p.nodes) * sizeof(int), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(down_nodes, p.down_nodes, static_cast<std::size_t>(p.nodes) * sizeof(int), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(up_ref1, p.up_ref1, node_int_bytes, cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(up_ref2, p.up_ref2, node_int_bytes, cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(down_ref1, p.down_ref1, node_int_bytes, cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(down_ref2, p.down_ref2, node_int_bytes, cudaMemcpyHostToDevice));
  if (p.edge_count) {
    ML_TRY(cudaMemcpy(edge_nodes, p.edge_nodes, static_cast<std::size_t>(p.edge_count) * sizeof(int), cudaMemcpyHostToDevice));
    ML_TRY(cudaMemcpy(components, p.components, static_cast<std::size_t>(4) * p.edge_count * sizeof(int), cudaMemcpyHostToDevice));
  }
  ML_TRY(cudaMemcpy(lengths, p.edge_lengths, static_cast<std::size_t>(p.nodes) * sizeof(double), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(pi, p.frequencies, static_cast<std::size_t>(p.states) * sizeof(double), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(eval, p.eigenvalues, static_cast<std::size_t>(p.states) * sizeof(double), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(evec, p.eigenvectors, static_cast<std::size_t>(p.states) * p.states * sizeof(double), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemcpy(rates, p.rates, static_cast<std::size_t>(p.categories) * sizeof(double), cudaMemcpyHostToDevice));
  ML_TRY(cudaMemset(scores, 0, std::max<std::size_t>(score_bytes, sizeof(double))));

  const auto start = Clock::now();
  const dim3 matrix_block(8, 8);
  const dim3 matrix_grid((p.states + 7) / 8, (p.states + 7) / 8,
                         std::min(65535, p.nodes * p.categories));
  make_transition_matrices<<<matrix_grid, matrix_block>>>(lengths, pi, eval, evec, rates,
    p.nodes, p.categories, p.states, branch_mode ? 0.5 : 0.15,
    branch_mode ? 1e-7 : 0.005, trans0, trans1, trans2);
  ML_TRY(cudaGetLastError());
  for (int begin = 0; begin < p.sites; begin += batch) {
    const int count = std::min(batch, p.sites - begin);
    const dim3 leaf_grid((count + 127) / 128, p.leaf_count);
    leaf_messages<<<leaf_grid, 128>>>(leaves, p.leaf_count, obs, trans0,
      p.taxa, begin, count, p.states, p.categories, batch, messages, scales);
    ML_TRY(cudaGetLastError());
    for (int level = 0; level < p.up_levels; ++level) {
      const int first = p.up_offsets[level], amount = p.up_offsets[level + 1] - first;
      if (!amount) continue;
      const dim3 g((count + 127) / 128, amount);
      combine_messages<<<g, 128>>>(up_nodes + first, amount, up_ref1, up_ref2, trans0,
        0, count, p.states, p.categories, batch, messages, scales);
      ML_TRY(cudaGetLastError());
    }
    for (int level = 0; level < p.down_levels; ++level) {
      const int first = p.down_offsets[level], amount = p.down_offsets[level + 1] - first;
      if (!amount) continue;
      const dim3 g((count + 127) / 128, amount);
      combine_messages<<<g, 128>>>(down_nodes + first, amount, down_ref1, down_ref2, trans0,
        p.nodes, count, p.states, p.categories, batch, messages, scales);
      ML_TRY(cudaGetLastError());
    }
    if (p.edge_count) {
      score_internal_edges<<<p.edge_count, 128>>>(edge_nodes, components, p.edge_count,
        trans0, trans1, trans2, pi, messages, scales, count, p.states, p.categories,
        batch, branch_mode, scores);
      ML_TRY(cudaGetLastError());
    }
    if (branch_mode && p.leaf_count) {
      score_pendant_edges<<<p.leaf_count, 128>>>(leaves, p.leaf_count, down_ref1, down_ref2,
        obs, p.taxa, begin, trans0, trans1, trans2, pi, messages, scales, count,
        p.states, p.categories, batch, p.edge_count, scores);
      ML_TRY(cudaGetLastError());
    }
  }
  ML_TRY(cudaDeviceSynchronize());
  if (score_bytes) ML_TRY(cudaMemcpy(host_scores, scores, score_bytes, cudaMemcpyDeviceToHost));
  if (kernel_seconds)
    *kernel_seconds = std::chrono::duration<double>(Clock::now() - start).count();
  if (peak_device_bytes) *peak_device_bytes = estimated_peak;
  cleanup();
  return true;
#undef ML_TRY
}
