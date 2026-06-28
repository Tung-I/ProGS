# ProGS Implementation Plan (initial roadmap)

Status: **scaffolding only** — no ProGS code written yet. This is the proposed
build order. Read `progs_paper_summary.md` and `INHERITED_KNOWLEDGE.md` first.

## Phase 0 — Reference & environment (DO THIS FIRST)
0a. **Find ProGS code.** Search for an official release (paper states none, but
    check authors' GitHub / arXiv updates). If none, the reference is **HAC**
    (https://github.com/YihangChen-ee/HAC) on **Scaffold-GS**
    (https://github.com/city-super/Scaffold-GS).
0b. **Stand up the HAC baseline** on Mip-NeRF360 `garden` (already staged) and
    reproduce HAC's single-bitrate size/PSNR. This is the trusted reference the
    progressive method must meet at LoD5. Lesson #0: reference before optimizing.
0c. **Environment:** HAC/Scaffold-GS need a Scaffold-GS rasterizer,
    `simple-knn`, a hash-grid encoder, and an arithmetic coder — NOT in the
    gsplat env. Create a dedicated env (likely Scaffold-GS's `environment.yml`
    adapted to this cluster's CUDA). Record exact steps in `progress_notes.txt`.
0d. **Vanilla 3DGS baseline** via the gsplat submodule for the 68 MB / 27.49 dB
    Mip360 reference row (sanity + apples-to-apples size baseline).

## Phase 1 — Octree LoD anchor representation
- Build the octree over Scaffold-GS anchors: `v_l = v_B / 2^(l_b + l)`, l_b=11,
  L=5; LoD l = union of levels 1..l (cumulative).
- Implement **anchor adjustment (Alg.1)**: per-level grad threshold
  `τ_g^l = τ_g·2^(βl)` (τ_g=5e-5, β=0.01); parent-child verification to keep
  strict octree; conflict-checked spawn into unoccupied voxels.
- Pruning: leaf anchors with accumulated opacity ≤ τ_o=0.5 over T=100 iters.
- **Milestone:** render each LoD; #anchors grows with level; coarse LoD renders
  a recognizable (blurry) whole scene.

## Phase 2 — Mutual-Information enhancement
- **Coarse-to-fine loss** `L_c2f`: render & supervise at every LoD,
  `(1/L) Σ_l [(1-0.2)L1^l + 0.2(1-SSIM^l)]`.
- **InfoNCE** `L_NCE`: parent↔child positive pairs, N_neg=100 (5% anchors/iter),
  τ_NCE=0.03, λ_NCE=0.005.
- **Milestone:** low-LoD PSNR improves vs Phase-1 ablation (the paper's MI claim).

## Phase 3 — Quantization + context entropy coding (the 45× story)
- Quant steps Q_0: f→1, s→0.001, o→0.2; quant-aware training (uniform noise)
  from iter ~13k; pause spawning during 13k–14k.
- Hash-grid context H (3D: 12 lvl res16–512 dim4; 2D: 4 lvl res128–1024 dim4),
  STE-binarized to {-1,+1}.
- Per-anchor Gaussian prior `(μ̂,σ̂)=MLP_d(h_i,h_{p_i})`, adaptive step
  `q_i=Q_0(1+tanh(MLP_q(...)))`; symbol prob via Gaussian CDF integration.
- Entropy loss `L_e` (Eq.16) from iter ~20k; sweep λ_e∈[5e-4,4e-3] for the R-D
  curve. Total loss Eq.17: `L_c2f + 0.01 L_vol + 0.005 L_NCE + λ_e L_e`.
- **Milestone:** real bitstream sizes (header + per-LoD chunks, 23 bits/child
  structural metadata); progressive R-D curve across LoD1..LoD5.

## Phase 4 — Evaluation & reproduction
- Mip-NeRF360 (9 scenes), then BungeeNeRF, Tanks&Temples.
- Metrics: PSNR/SSIM/LPIPS + size(MB) per LoD; **plot R-D, verify monotonic**.
- Targets (Mip360): ProGS-HR LoD5 ≈ 27.66 dB @ 29.81 MB; LoD1 ≈ 21.88 @ 9.85 MB.
  BungeeNeRF HR 28.11/0.923/0.088/47.70; T&T HR 24.47/0.865/0.151/19.43.
- Compare vs HAC / CompGS at matched protocol; PSNR is the cross-impl anchor.

## Risks / open questions
- No public ProGS code confirmed → reimplementation effort is non-trivial
  (octree + MI + entropy on top of HAC). Budget Phase 0a accordingly.
- Arithmetic-coder choice (e.g. torchac) and exact bit accounting must match the
  paper's bitstream definition for size numbers to be comparable.
- Cluster CUDA (13.0) vs Scaffold-GS/HAC's expected toolchain — extension builds
  may need patching (mirrors lctvgs gsplat build experience).
