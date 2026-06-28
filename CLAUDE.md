# CLAUDE.md — ProGS

This file guides Claude Code when working in the **ProGS** repo. These
instructions OVERRIDE default behavior; follow them exactly.

## Project Goal

Implement and reproduce **ProGS: Towards Progressive Coding for 3D Gaussian
Splatting** (arXiv 2603.09703v1). ProGS is the first *progressive* codec for
3DGS: coarse representations decode first and refine progressively (adaptive
bitrate / streaming), achieving up to **45× storage reduction** vs vanilla 3DGS
at full LoD and **144×** at the coarsest LoD.

The full method extraction (read this first) is in
**`notes/progs_paper_summary.md`**. The transferable lessons from a sibling
project (LapisGS reproduction in `../lctvgs`) are in
**`notes/INHERITED_KNOWLEDGE.md`** — read it before designing the pipeline; it
will save days. The current build plan is **`notes/progs_implementation_plan.md`**.

### One-paragraph orientation
ProGS is **anchor-based**: it builds on the **Scaffold-GS + HAC** lineage, NOT
on per-Gaussian 3DGS. Scene = an **octree** of anchors over L=5 LoDs; LoD `l`
contains all anchors from levels 1..l. Quality at low LoDs is propped up by a
**Mutual-Information enhancement** (InfoNCE parent↔child + coarse-to-fine
multi-level photometric loss). Storage comes from **context-based entropy
coding** (hash-grid context predicting per-anchor Gaussian priors) +
quantization-aware training. This is architecturally *different* from LapisGS
(per-Gaussian, resolution-pyramid) — see INHERITED_KNOWLEDGE for what does and
does not transfer.

## Environment Setup (SLURM, L40S GPUs — same cluster as ../lctvgs)

The shared gsplat conda env is at `$WORK/conda/envs/gsplat`. Reuse this env
block at the top of every run script:

```bash
WORK_DIR="/work/pi_rsitaram_umass_edu/tungi"
CONDA_ENV="$WORK_DIR/conda/envs/gsplat"
CUDA_DIR="$WORK_DIR/cuda-13.0"
unset CC CXX
export CUDAHOSTCXX="$CONDA_ENV/bin/g++"
export CUDA_HOME="$CUDA_DIR"
export PATH="$CONDA_ENV/bin:$CUDA_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_ENV/lib:$CUDA_DIR/lib64:$LD_LIBRARY_PATH"
export PYTHONPATH="$WORK_DIR/ProGS/gsplat:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

**IMPORTANT env caveat:** ProGS's *reference* implementation is built on the
**HAC** codebase (Scaffold-GS rasterizer `diff-gaussian-rasterization`,
`simple-knn`, a hash-grid encoder `gridencoder`/tinycudann, and an arithmetic
coder). These are **not** part of the gsplat env. Expect to either (a) create a
dedicated env for the HAC/Scaffold-GS extensions, or (b) port the anchor +
entropy modules onto a backend of choice. Decide this explicitly in the plan;
do not assume the `gsplat` env already has Scaffold-GS rasterization.

Submit jobs with `sbatch <script>.sh`; check `squeue -u tungichen_umass_edu`.
Per `../lctvgs` history, long runs were often done in **interactive L40S
sessions** rather than sbatch — both are fine.

## Key Paths

- **Repo**: `/work/pi_rsitaram_umass_edu/tungi/ProGS/`
- **gsplat submodule**: `gsplat/` — pinned to `fca0873` (Tung-I/gsplat-lctvgs).
  Provides a per-Gaussian 3DGS trainer (`gsplat/examples/simple_trainer.py`).
  Useful as a vanilla-3DGS baseline / rasterization reference; ProGS proper is
  anchor-based.
- **Sibling project (knowledge source)**: `../lctvgs/` — LapisGS/EvoGS/CityGS
  reproductions. See its `notes/` and `documentation/` for protocol details.
- **Datasets**: `/work/pi_rsitaram_umass_edu/tungi/datasets/`
  - Mip-NeRF360 scenes (e.g. `garden/`, `counter/`) — ProGS's primary benchmark
  - For LapisGS-style res pyramids: `*_lapis` datasets exist (see lctvgs notes)
  - ProGS also evaluates BungeeNeRF and Tanks&Temples (not yet staged here)
- **Results**: `results/` — name `{scene}_{variant}/` (mirror lctvgs convention)

## Paper Targets (from `notes/progs_paper_summary.md`)
- Mip-NeRF360 ProGS-HR (LoD5): PSNR 27.66 / size 29.81 MB; LoD1: 21.88 / 9.85 MB
- BungeeNeRF ProGS-HR: 28.11 / 0.923 / 0.088 / 47.70 MB
- Tanks&Temples ProGS-HR: 24.47 / 0.865 / 0.151 / 19.43 MB
- L=5 LoDs; base depth l_b=11; report **rate–distortion across LoDs** (must be
  monotonic) — this progressive R-D curve is THE headline result.

## Working Conventions (inherited — see INHERITED_KNOWLEDGE.md)
1. **Get a ground-truth reference BEFORE optimizing.** The single biggest time
   sink in lctvgs was chasing wrong/misattributed paper numbers at the wrong
   resolution for 4 iterations. Run the official code (or a trusted baseline)
   first to fix the target, then reproduce.
2. **Match the evaluation protocol exactly** (resolution, test split, metric
   net). Mip-NeRF360 convention: cap finest res to 1600px width; test split =
   every 8th image (llffhold=8). LPIPS net differs across impls (Alex vs VGG) —
   PSNR is the robust cross-impl metric.
3. **Commit hygiene with the gsplat submodule**: see `notes/git_commit_workflow.txt`.
   Watch for stray top-level PLYs not caught by `.gitignore` and ensure the
   submodule SHA is pushed to `gsplat-lctvgs` before pinning.
4. **Progress log**: keep a running log in `progress_notes.txt` (repo root) and
   per-experiment notes in `notes/`.

## Memory
Persist non-obvious project facts to your file-based memory and keep
`notes/` + `progress_notes.txt` current so the next session can resume cold.
