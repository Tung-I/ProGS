# Inherited Knowledge — from the LapisGS reproduction (`../lctvgs`)

This file transfers hard-won experience from a sibling project (reproducing
LapisGS / EvoGS / CityGS with a gsplat backend) so a fresh Claude session can
start ProGS with priors instead of cold. Source of truth for the originals:
`../lctvgs/notes/` and `../lctvgs/documentation/`.

ProGS and LapisGS are both **progressive/streaming 3DGS** methods, so the
*process* lessons transfer strongly even though the *architectures* differ.

---

## 0. The single most important lesson
**Establish a ground-truth reference BEFORE you optimize anything.**
On LapisGS we burned **four full iterations (v1–v4)** chasing a "paper target"
SSIM curve (0.82→0.913, increasing) that turned out to be **misattributed**
(probably cross-scene averages / a different protocol) AND we trained/evaluated
at the **wrong resolution** (~10× too many pixels). Only after running the
*official code* to produce per-scene, native-resolution ground truth did the
reproduction click (v5 matched it).

For ProGS: get the **official/HAC baseline numbers** and the **exact R-D
protocol** first. Don't trust a remembered table; reproduce the reference, then
match it. The headline ProGS result is a *rate–distortion curve across LoDs* —
make sure you can plot the reference curve before chasing yours.

## 1. Evaluation protocol must match EXACTLY
- **Resolution matters enormously.** Mip-NeRF360 convention caps the finest
  image to **1600px width**, then downsamples ÷2/4/8. LapisGS v1–v4 trained at
  648/1297/2594/5187px (full÷{8,4,2,1}) = ~10× the pixels of the paper, which
  made every metric look wrong. Decide and document the exact train/eval
  resolution per LoD up front.
- **Test split**: Mip-NeRF360 uses **every 8th image** as test (llffhold=8).
- **LPIPS net differs** across implementations (AlexNet vs VGG) → LPIPS is NOT
  directly comparable cross-impl. **PSNR is the robust cross-impl metric**; use
  it as the primary check, treat LPIPS as same-impl-only.
- **In-training "PSNR" can be bogus.** The official LapisGS in-loop eval printed
  ~14 dB for enhancement layers while the *saved* models rendered fine. Always
  evaluate from saved checkpoints with a standalone eval script, not the live
  training log.

## 2. Progressive-layer mechanics (LapisGS → ProGS analogies)
LapisGS freezes a coarse "anchor" model and adds new Gaussians per finer layer;
ProGS instead grows an octree of anchors and supervises every LoD. Shared
pitfalls we already hit:
- **Per-level vs cumulative eval**: LapisGS reported each layer at its *native*
  resolution (SSIM *decreases* L0→L3 because finer images are harder) AND a
  *fixed-resolution* streaming eval (PSNR *increases* monotonically L0→L3).
  These tell different stories — report both and label them. ProGS's
  coarse-to-fine loss explicitly renders/supervises at every LoD, so expect to
  evaluate at every LoD; the monotonic R-D curve is the streaming story.
- **Opacity handling around densify is subtle.** A LapisGS bug forced spawned
  children to a fixed near-prune-floor opacity → they were never pruned (model
  bloated to 10M+ Gaussians) yet near-invisible. The fix: **children inherit the
  parent's current opacity** (like standard densify). ProGS has its own
  pruning (τ_o=0.5 accumulated opacity over T=100) and anchor spawning — watch
  the same class of "spawned thing parked at a threshold" bugs.
- **Don't restrict densification to only-new primitives** if the algorithm
  expects the whole model to be refinable; LapisGS v1/v2 stalled because new
  Gaussians could never split coarse anchors. Match the paper's growth rule.
- **Gradient normalization conventions differ** between gsplat (per
  camera-Gaussian pair, in packed mode) and inria-3DGS (per frame). They turned
  out equivalent for LapisGS, but verify before assuming, since ProGS's anchor
  spawning is gradient-thresholded (`τ_g^l`).

## 3. Backend reality check (IMPORTANT for ProGS)
The lctvgs work used **gsplat** (per-Gaussian, `DefaultStrategy` densification).
**ProGS is Scaffold-GS/HAC-based (anchors + neural Gaussians + hash-grid context
entropy coding).** That stack needs CUDA extensions gsplat does NOT provide:
the Scaffold-GS anchor rasterizer, `simple-knn`, a hash-grid encoder, and an
arithmetic coder. So:
- The gsplat submodule here is a **vanilla-3DGS baseline / rasterization
  reference**, not the ProGS engine.
- Plan to **start from HAC** (which already has Scaffold-GS + hash-grid context
  + entropy model) and add ProGS's octree LoD + MI losses + progressive
  bitstream, OR port those pieces deliberately. Don't assume gsplat code drops in.
- Create a **dedicated conda env** for the Scaffold-GS/HAC extensions if needed;
  the `$WORK/conda/envs/gsplat` env is built for gsplat's CUDA 13 toolchain.

## 4. Cluster / ops notes (same environment)
- SLURM, L40S GPUs (46 GB). Env block + paths are in `CLAUDE.md`. Submit with
  `sbatch`; many long runs in lctvgs were done in **interactive L40S sessions**
  with `nohup ... &` instead — both work.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was needed to avoid OOM
  fragmentation on big models.
- COLMAP: the installed binary does **not** support `--Mapper.min_num_inliers`.
- Datasets live in `$WORK/datasets/`. Mip-NeRF360 `garden`/`counter` are staged
  and were used for LapisGS; reuse them. BungeeNeRF + Tanks&Temples need staging.
- SfM init is critical: empty `points3D` → catastrophic quality. Always verify
  the SfM point cloud is non-empty before training.

## 5. Repo / git hygiene (gsplat submodule)
See `notes/git_commit_workflow.txt`. Two traps that already bit us:
1. **Stray top-level PLYs** (`merged.ply`, `compressed.ply`) are NOT caught by
   `results/**/ply/`; the `.gitignore` here adds a `results/**/*.ply` catch-all.
   Always size-check untracked files before `git add -A` (a near-miss 15 GB
   commit happened in lctvgs).
2. **Submodule SHA must be pushed to its own remote** (`gsplat-lctvgs`) before
   pinning it in the parent, or fresh clones break. Inside the gsplat submodule,
   remote `lctvgs` = our fork; `origin` = nerfstudio upstream (never push there).

## 6. Cross-references in `../lctvgs`
- `documentation/lapisgs_reproduction.md` — full LapisGS-on-gsplat mapping
- `notes/lapisgs_official_reference.md` — how official ground truth was produced
- `notes/status_2026_06_26.md` — multi-method status snapshot
- `progress_notes.txt` — running experiment log
