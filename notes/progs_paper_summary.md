# ProGS Paper Summary (method extraction)

**Paper:** ProGS: Towards Progressive Coding for 3D Gaussian Splatting,
arXiv 2603.09703v1. Implemented "on top of the HAC framework" in PyTorch,
trained on a single RTX 4090 (Ubuntu 20.04). No public code link stated in the
paper text.

> This is a distilled extraction (from the arXiv HTML). Verify equations/numbers
> against the PDF before relying on exact constants. Section numbers reference
> the paper.

## 1. Core idea & where it sits
First **progressive** codec for 3DGS: decode coarse first, refine progressively
→ bandwidth-adaptive streaming. Contrasts:
- **Scaffold-GS / HAC**: great compression, single-bitrate (not progressive).
- **Octree-GS**: LoD-structured but no entropy coding → limited rate-distortion.
- **ProGS** = strict octree hierarchy + adaptive anchor adjustment + Mutual-Info
  enhancement + context-based entropy coding → progressive transmission.

**It is anchor-based (Scaffold-GS lineage), NOT per-Gaussian.** Each anchor
predicts a small set of neural Gaussians via MLPs (Scaffold-GS style).

## 2. Octree LoD representation
- L = 5 levels. Voxel size at level l: `v_l = v_B / 2^(l_b + l)`, with `v_B` =
  bounding-box length, base depth `l_b = 11`, l = 1..L.
- **LoD l contains all anchors from levels 1..l** (cumulative; coarse→fine).
- Construction: SfM bbox → octree cells at exponentially decreasing voxel sizes;
  init anchors from SfM at finest level; adaptively grow/prune during training.

## 3. Mutual-Information (MI) enhancement — props up low LoDs
All LoDs target the same scene, so increase MI between parent↔child octree nodes.
- **(A) InfoNCE loss** `L_NCE`: parent & child anchors = positive pair, unrelated
  anchors = negatives. τ_NCE = 0.03; N_neg = 100 (sample 5% of anchors/iter).
- **(B) Coarse-to-fine loss** `L_c2f`: multi-level photometric supervision —
  `L_c2f = (1/L) Σ_{l=1..L} [(1-λ_ssim) L1^l + λ_ssim (1 - SSIM^l)]`, λ_ssim=0.2.
  Forces lower-level anchors to independently represent the WHOLE scene (render
  at each LoD, supervise each).

## 4. Training schedule (Fig. 5) & total loss
- iter 0–1,600: standard 3DGS-style warmup
- iter 1,600–13,000: activate **anchor adjustment**; switch to `L_c2f`
- iter 13,000–14,000: start **quantization-aware training** (uniform noise);
  pause anchor spawning
- iter 20,000–end: add **entropy regularizer** `L_e`

**Total loss (Eq.17):** `L = L_c2f + λ_vol·L_vol + λ_NCE·L_NCE + λ_e·L_e`
- λ_vol = 0.01 (volume/sparsity reg), λ_NCE = 0.005,
  λ_e ∈ [5e-4, 4e-3] (swept → the rate–distortion knob).

**Anchor adjustment (Alg.1), each iter:**
1. Candidate determination: per-level grad threshold `τ_g^l = τ_g · 2^(β l)`,
   τ_g = 5e-5, β = 0.01. Flag Gaussians with grad-norm above threshold.
2. Parent-child verification: if a level-l candidate's level-(l-1) parent is
   missing, queue a parent candidate (keep strict octree).
3. Spawn: instantiate only if target voxel unoccupied (conflict check).
**Pruning:** drop leaf anchors with accumulated opacity ≤ τ_o = 0.5 over T=100 it.

## 5. Quantization + context entropy coding (the 45× story)
- **Quant steps `Q_0`:** features f → 1, scales s → 0.001, offsets o → 0.2.
- **Hash-grid context `H`** (mixed 3D+2D, binarized to {-1,+1} via STE):
  3D branch: 12 levels, res 16–512, dim 4. 2D branch: 4 levels, res 128–1024, dim 4.
- Per anchor i, predict Gaussian prior from own + parent hash features:
  `(μ̂_i, σ̂_i) = MLP_d(h_i, h_{p_i})`,
  `q_i = Q_0 · (1 + tanh(MLP_q(h_i, h_{p_i})))` (adaptive quant step).
  Symbol prob: `p(Â_i) = Φ_i(Â + q/2) − Φ_i(Â − q/2)` (integrate Gaussian).
- **Entropy loss (Eq.16):** `L_entropy = Σ_i Σ_j −log2 p(Â_{i,j})`,
  j over D^f + D^s + D^o dims. Plus hash-grid bit cost `L_hash` (Eq.13).
  `L_e = (L_entropy + L_hash) / (N·(D^f+D^s+D^o))`.
- **Bitstream:** header (hash-grid + MLP params, amortized) once; per-LoD chunk =
  structural metadata (23 bits/child: 20 parent idx + 3 octant) + entropy-coded
  attributes; root anchor coords stored verbatim, deeper levels reconstructed
  deterministically from the voxel grid.

## 6. Attribute dims & key hyperparameters
- D^f = 32 (features), D^s = 6 (scales), D^o = 10 (offsets).
- L = 5, l_b = 11, T = 100, τ_o = 0.5, τ_g = 5e-5, β = 0.01,
  τ_NCE = 0.03, N_neg = 100, λ_ssim = 0.2, λ_vol = 0.01, λ_NCE = 0.005,
  λ_e ∈ [5e-4, 4e-3].
- Enc ~0.4–1.8 s/level, dec ~1.1–3.8 s/level; render 155–227 FPS.

## 7. Datasets & metrics
- Mip-NeRF360 (9 scenes), BungeeNeRF (6), Tanks&Temples. Metrics: PSNR↑, SSIM↑,
  LPIPS↓, file size (MB)↓. Report R-D across LoDs (must be monotonic).

## 8. Headline results (Table I)
| Dataset | Method | PSNR | SSIM | LPIPS | Size MB |
|---------|--------|-----:|-----:|------:|--------:|
| Mip360 | 3DGS | 27.49 | 0.970* | 0.031* | 68.46 |
| Mip360 | ProGS-HR (LoD5) | 27.66 | 0.817 | 0.210 | 29.81 |
| Mip360 | ProGS-LR (LoD1) | 21.88 | 0.642 | 0.400 | 9.85 |
| Mip360 | HAC-highrate | 27.77 | 0.811 | 0.230 | 21.87 |
| Mip360 | CompGS | 27.26 | 0.800 | 0.240 | 16.50 |
| Bungee | ProGS-HR | 28.11 | 0.923 | 0.088 | 47.70 |
| T&T | ProGS-HR | 24.47 | 0.865 | 0.151 | 19.43 |

\* the Mip360 3DGS SSIM/LPIPS row looks anomalous in the fetched table (0.970 /
0.031) — likely an extraction artifact; re-check against the PDF.

Claims: ~45× vs vanilla 3DGS at full LoD; ~144× at LoD1; at LoD5 comparable/
superior to HAC/CompGS/RDO-Gaussian; monotonic R-D across progressive levels.

## 9. Implications for our implementation
- Reference codebase = **HAC** (https://github.com/YihangChen-ee/HAC), which
  itself builds on **Scaffold-GS** (https://github.com/city-super/Scaffold-GS).
  Start by getting HAC running as the non-progressive baseline, then add the
  octree LoD + MI + progressive bitstream on top. **Confirm code availability**
  for ProGS itself before reimplementing from scratch.
- Needs CUDA extensions outside the gsplat env: Scaffold-GS
  `diff-gaussian-rasterization` (anchor variant), `simple-knn`, a hash-grid
  encoder, and an arithmetic/range coder. Plan the env explicitly.
