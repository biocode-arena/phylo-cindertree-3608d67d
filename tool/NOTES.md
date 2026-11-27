# CinderTree 0.1.0

CinderTree is a source-built maximum-likelihood tree estimator. Its public
interface is:

```sh
./build.sh
NBB_DEVICE=auto ./run.sh <msa.fasta> <out.nwk> <threads>
```

`NBB_DEVICE` accepts `auto` (the default), `cpu`, or `gpu`. The program never
sets `CUDA_VISIBLE_DEVICES`; logical CUDA device 0 is therefore the first device
selected by the harness. `gpu` fails with a CUDA error if kernels cannot run.
`cpu` invokes a separately linked C++ executable and neither loads CUDA nor
requires a CUDA toolkit. If `nvcc` is absent, `build.sh` simply omits the CUDA
executable. The run writes only the requested output path and writes no files
in its installation directory.

## Algorithm

Input is detected as DNA or protein and packed into valid/state bit planes.
Gaps and unknown characters are missing data. IUPAC nucleotide ambiguity and
protein B/Z/J ambiguity are represented as state masks in the likelihood.

The starting topology is neighbor joining (NJ). DNA pair distances use a
gamma-corrected Kimura two-parameter count with pairwise gap deletion; protein
distances use a gamma-corrected 20-state equal-input count. The distance
correction shape is 0.68. CUDA performs an exact scan of the NJ Q criterion at
every join. CPU uses exact NJ through 2,500 taxa and a bounded 16-neighbor
candidate NJ above that size. NJ limb lengths initialize the ML branches.
CUDA runs two distance starts (shapes 0.68 and 1.5) and ultimately retains the
locally optimized tree with greater likelihood; CPU uses one start.

The DNA likelihood is a reversible four-state GTR-form rate matrix with
empirical base frequencies, transition exchangeability 2.5, and the other four
exchangeabilities 1.0. The protein likelihood is the published LG matrix in
the A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V order. The LG constants are model
data, not source from or a call to another tree program. Both models use four
equal-weight discrete-gamma categories (shape 0.5), with mean-one rates:

```text
0.033387753  0.251915918  0.820268482  2.894427847
```

The symmetric transform of Q is diagonalized once. Felsenstein conditional
likelihood messages are then computed in both directions on every edge, with a
per-site/per-category log scale. For an internal edge, its four incoming
messages give the likelihoods of the current split and both NNI alternatives.
NNIs are ranked by full alignment log-likelihood gain; a maximal separated set
is applied per round so adjacent edits do not conflict. The alternative edge
is evaluated near the star-tree boundary and is subsequently length-optimized.
Branch coordinate passes test half/current/double lengths on all internal and
terminal edges. Branch passes precede the search, follow accepted NNI batches,
and finish the search. The default GPU NNI limits are 8 rounds through 2,000
taxa, 6 through 5,000 taxa, and 5 above that; search stops early when no NNI is
accepted. Two polish rounds follow. This is an NNI hill climb; SPR is not
implemented.

The following development overrides exist for reproducibility, but are not set
by `run.sh`: `NBB_ML_ROUNDS`, `NBB_STARTS`, `NBB_GAMMA_ALPHA`, `NBB_ML_ALPHA`,
`NBB_KAPPA`, and `NBB_EMPIRICAL_GTR`.

## CUDA work and transfers

CUDA mode performs substantive work in these stages:

1. Transfer the packed alignment bit planes. A pair-distance kernel uses
   popcount on valid and state-XOR masks and writes the symmetric float distance
   matrix. A row-sum kernel initializes NJ.
2. For every NJ join, a grid-stride kernel scans the complete active Q matrix,
   a second reduction selects the exact minimum, and an update kernel creates
   the new distance row and row sums. Only the selected pair/limb statistics
   return to the host; the distance matrix remains on device.
3. Transfer site-major state masks, oriented topology arrays, branch lengths,
   equilibrium frequencies, the Q eigensystem, and rate categories. A matrix
   kernel creates transition matrices for current and candidate lengths.
4. For each bounded site batch, leaf, upward-level, and downward-level kernels
   create scaled directional conditional-likelihood vectors. Quartet kernels
   score all three NNI arrangements for every internal edge. Separate edge
   kernels score internal and terminal branch-length candidates. Only three
   accumulated double scores per tested edge return to the CPU, which applies
   topology edits.

The site batch is chosen to target at most 1.5 GiB for messages and scale
vectors and is capped at 1,024 sites. The principal likelihood allocation is
`2 * (2n-2) * 4 * (states+1) * batch * sizeof(float)`. The implementation also
has a 12 GiB hard bound on its calculated likelihood allocation and a 2 GiB
bound on the float distance matrix, both comfortably below the requested
28 GiB limit. It never allocates an all-sites CLV array.

Calculated peak device allocations observed in release runs were 15,396,260
bytes for `dev/mini`, 1,600,804,900 bytes for the 10,000 by 1,200 scaling input,
and 787,996,836 bytes for the 500 by 41,000 protein scaling input. The campaign
shared sampler alternated between about 968 and 2,110 MiB during the 10k stages
at 84--98% utilization, and held about 1,340 MiB at 95--100% utilization during
the long protein likelihood kernels. Those sampled figures include CUDA
context/caching and potentially concurrent campaign activity; the allocation
figures above are CinderTree's explicit buffers.

## Development measurements

Only `dev/mini` was present in this worker (the other table entries were not
mounted), so it is the only accuracy result below. RF was checked by parsing
both Newick files, canonicalizing every nontrivial unrooted split, checking the
taxon sets, and dividing the symmetric difference by `2*(n-3)`. All reported
trees had 60 distinct taxa and 57 nontrivial splits.

Build command used throughout:

```sh
cd treebuild
./build.sh
```

### Iteration 1: packed distances plus exact NJ

Hypothesis: bit-plane popcount distances and exact NJ provide a fast, robust
starting checkpoint before likelihood refinement.

```sh
/usr/bin/time -f 'wall=%e rss=%MKB' \
  env NBB_DEVICE=cpu NBB_ML_ROUNDS=0 \
  ./run.sh ../../dev/mini/msa.fasta /tmp/baseline-finaldist.nwk 8
```

Output check: 60/60 unique taxa, binary Newick; RF 32, normalized RF 0.2807;
wall 0.01 s, RSS 7,416 KiB. Decision: keep as the starting tree, not as the
final estimator.

### Iteration 2: GPU directional pruning and NNI

Hypothesis: all-edge directional messages permit full-alignment NNI scores
without re-pruning separately for each candidate.

```sh
/usr/bin/time -f 'wall=%e rss=%MKB' \
  env NBB_DEVICE=gpu NBB_GAMMA_ALPHA=.8 NBB_ML_ROUNDS=5 \
  ./run.sh ../../dev/mini/msa.fasta /tmp/cinder-ml.nwk 8
```

The first implementation improved RF to 22 (normalized 0.193) and its
edge-rooted reconstructions of the same full-tree log likelihood had a spread
near 0.001. Wall time was 1.02 s in that early version, including a redundant
second CUDA context probe. Decision: keep the kernel design, remove the extra
probe, and improve branch scheduling.

### Iteration 3: branch/NNI interleaving and distance tuning

Hypothesis: NJ lengths bias local NNI decisions; coarse ML length passes before
and between NNI batches should improve the basin reached. This reduced
normalized RF from 0.193 to 0.140 at distance shape 0.8. A public-data-only
shape sweep was then run:

```sh
for alpha in 0.60 0.62 0.64 0.66 0.68 0.70 0.72 0.74 0.76 0.78; do
  NBB_DEVICE=gpu NBB_GAMMA_ALPHA=$alpha NBB_ML_ROUNDS=8 \
    ./run.sh ../../dev/mini/msa.fasta /tmp/grid-$alpha.nwk 8
done
```

Shapes 0.68 and 0.70 both gave RF 6 (normalized 0.0526); 0.68 had the greater
final likelihood and was kept. Shape 0.25 gave normalized RF 0.333 and was
rejected. A cherry-count estimate of all six GTR exchangeabilities was also
tested with `NBB_EMPIRICAL_GTR=1`; it regressed to normalized RF 0.193, so the
estimator remains available only as a documented development switch and is off
by default.

### Release checks

```sh
/usr/bin/time -f 'wall=%e rss=%MKB' env NBB_DEVICE=gpu \
  ./run.sh ../../dev/mini/msa.fasta /tmp/release-mini-gpu.nwk 8
/usr/bin/time -f 'wall=%e rss=%MKB' env NBB_DEVICE=cpu \
  ./run.sh ../../dev/mini/msa.fasta /tmp/release-mini-cpu.nwk 8
```

GPU: RF 6, normalized RF 0.0526, wall 0.86 s, RSS 153,488 KiB in the measured
shared run. CPU: the same 57 splits (CPU/GPU topology RF 0), wall 0.11 s, RSS
9,544 KiB. GPU `mini` time is dominated by CUDA context startup; the two NJ
kernel sets each took about 0.001 s and their likelihood searches took 0.008 s
and 0.006 s.

For scaling only, a development-only generator repeated and renamed sequences
from the public mini alignment, extended them to the requested length, and for
the protein case translated A/C/G/T to E/F/I/L. These inputs have no meaningful
accuracy interpretation. Exact commands run were:

```sh
/usr/bin/time -f 'wall=%e rss=%MKB' bash -c \
 'NBB_DEVICE=gpu ./run.sh <(python3 ../devgen.py ../../dev/mini/msa.fasta 10000 1200 ACGT) /tmp/release-10k.nwk 8'
/usr/bin/time -f 'wall=%e rss=%MKB' bash -c \
 'NBB_DEVICE=gpu ./run.sh <(python3 ../devgen.py ../../dev/mini/msa.fasta 500 41000 EFIL) /tmp/release-aa-long.nwk 8'
```

The 10k DNA-shaped run took 5.98 s wall and 185,508 KiB host RSS, including two
exact-NJ/ML starts; each exact NJ took about 1.75 s. The output contained all
10,000 unique names and 9,997 nontrivial splits. The long protein-shaped run
took 15.37 s wall and 223,232 KiB host RSS, and contained all 500 unique names
in a binary tree. A 60-taxon protein smoke input was also run on CPU and GPU;
their unrooted topology RF was 0.

Fresh-copy tests built once, changed every file in the installed copy to
read-only, and successfully wrote output under `/tmp`. A second fresh copy was
built with `PATH=/usr/bin:/bin` (no `nvcc` visible); it produced only the CPU
binary and completed `NBB_DEVICE=auto`. With `CUDA_VISIBLE_DEVICES` empty,
`auto` fell back to CPU and explicit `gpu` returned a clear CUDA error. An
AddressSanitizer/UBSan CPU run on mini completed without a report.

## References and limits

- Saitou and Nei, neighbor joining: https://doi.org/10.1093/oxfordjournals.molbev.a040454
- Felsenstein, pruning likelihood: https://doi.org/10.1007/BF01734359
- Yang, discrete-gamma rate variation: https://doi.org/10.1007/BF00160154
- Le and Gascuel, LG: https://doi.org/10.1093/molbev/msn067
- Published LG parameter table consulted during development:
  https://sources.debian.org/src/paml/4.8%2Bdfsg-1/dat/lg.dat/

No external phylogenetics executable or library is called, linked, or vendored.
Important limits are the lack of SPR, fixed gamma shape/rate weights, the
restricted default GTR exchangeabilities, approximate CPU NJ above 2,500 taxa,
and no site-pattern compression. Pairwise deletion can make the starting
distance noisy when two very gappy sequences overlap at few sites; the ML pass
does use all observed characters. GPU multi-start and CPU single-start can
legitimately converge to different local optima, although the common one-start
algorithm was explicitly checked above.
