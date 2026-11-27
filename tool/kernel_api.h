#pragma once

#include <cstddef>
#include <cstdint>

// All buffers are owned by the caller.  Bit planes use
// ((plane * words + word) * taxa + taxon) layout.
struct NjResultBuffers {
  int *child_a;       // taxa-3 entries
  int *child_b;       // taxa-3 entries
  double *length_a;   // taxa-3 entries
  double *length_b;   // taxa-3 entries
  int final_nodes[3];
  double final_lengths[3];
};

struct MlPlan {
  const std::uint32_t *observations;  // site-major [site * taxa + taxon]
  int taxa;
  int sites;
  int nodes;
  int states;
  int categories;
  int root;
  const int *leaves;
  int leaf_count;
  const int *up_nodes;
  const int *up_offsets;              // up_levels + 1
  int up_levels;
  const int *down_nodes;
  const int *down_offsets;            // down_levels + 1
  int down_levels;
  const int *up_ref1;                 // node-indexed incoming message slots
  const int *up_ref2;
  const int *down_ref1;
  const int *down_ref2;
  const int *edge_nodes;              // child node identifying an internal edge
  const int *components;              // four message slots per internal edge
  int edge_count;
  const double *edge_lengths;         // node-indexed parent-edge lengths
  const double *frequencies;
  const double *eigenvalues;
  const double *eigenvectors;         // columns are eigenvectors
  const double *rates;
  int batch_sites;
};

#ifdef NBB_CUDA
bool nbb_cuda_check(char *message, int message_capacity);
bool nbb_cuda_neighbor_joining(const std::uint64_t *bits, int taxa, int words,
                               int states, double gamma_alpha,
                               NjResultBuffers &out, char *message,
                               int message_capacity);
bool nbb_cuda_ml_scores(const MlPlan &plan, bool branch_mode,
                        double *scores, double *kernel_seconds,
                        std::size_t *peak_device_bytes,
                        char *message, int message_capacity);
#endif
