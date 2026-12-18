# DRPose diffusion performance

## Checkpoint-compatible inference optimization

This change leaves model parameter names, dimensions, the default DDIM schedule,
eta=1, proposal count, flip TTA, and all-step output unchanged. Floating-point
round-off may differ because shared operations are evaluated over smaller batches.
No H36M accuracy or GPU speedup is claimed without measurement.

- Fixed normalized Chebyshev polynomials are computed once and stored as a
  non-persistent device buffer instead of recomputed/transferred for every GCN.
- Each input view's 2D condition is computed once for its entire denoising chain.
- AdaLN conditioning is computed once per input/frame/joint/timestep and shared
  across independent hypotheses. The actual denoiser still processes every hypothesis.
- Learned adjacency is normalized once per GraphNet call and broadcast across
  poses, instead of materializing identical batched graphs twice.
- DDIM transition coefficients are vectorized outside the sampling loop.
  Noise reconstruction keeps schedule coefficient calculations in FP64 but uses
  the pose dtype for pose-sized arithmetic, avoiding FP64 expansion on GPUs.
  At the last step, unused noise prediction is skipped.
- The non-flip path returns the same six-dimensional tensor as flip sampling.

## Test on the target machine

From the repository root:

```bash
python -m unittest discover -s tests -v
DRPOSE_TEST_DEVICE=cuda python -m unittest discover -s tests -v
```

The tests use synthetic inputs and no external weights; they compare fixed-seed
sampling to the original repeated-condition layout and verify that condition
encoding runs once per view. Run with the real Human3.6M weights before adopting.

```bash
python main.py --test --previous_dir checkpoint/pretrained/cpn_dcgct_4794 \
  --init_model dcgct -k cpn_ft_h36m_dbb --sampling_timesteps 10 \
  --num_proposals 10 --batch_size 32 --profile_diffusion
```

`--sampling_timesteps` is a correctly spelled alias for the existing
`--samplimg_timestep`. Profiling reports synchronized model (initial estimator
+ diffusion) and metric wall time separately, excluding DataLoader wait and H2D
input transfer. Synchronization is optional and introduces overhead.

Suggested sweep with fixed seed, hardware, weights, batch size and dataset:

| Experiment | H | K | Other flags |
|---|---:|---:|---|
| single-pose refinement | 1 | 1, 2, 4 | defaults |
| multiple hypotheses | 10 | 2, 4, 8, 16, 200 | defaults |
| large hypothesis count | 200 | 4, 8, 16, 200 | reduce batch size if needed |
| optional fast precision | same as baseline | same as baseline | `--diffusion_amp` |
| optional no TTA | same as baseline | same as baseline | `--no_flip` |
| optional deterministic DDIM transition | same as baseline | same as baseline | `--ddim_eta 0` |
| final pose only | same as baseline | same as baseline | `--diffusion_final_only` |

Reduce batch size when H is large: the denoiser activation size scales with B*H.
Try BF16 only on a supported CUDA GPU, compare accuracy against FP32, and
evaluate no-flip and eta=0 independently rather than treating them as equivalent
optimizations. The default keeps all steps because the current evaluation logs the
globally best step using evaluation ground truth. Final-only reports a different
protocol and is for deployment or an explicit final-step benchmark.
Likewise p_best/j_best are oracle metrics: do not interpret them as accuracy of
an automatically selected pose.

The existing H1/K1 log reports p_avg MPJPE 47.94 mm, H2/K2 p_avg also
47.94 mm, H10/K200 47.77 mm and H200/K200 47.54 mm. These are different
H/K settings and selected-step metrics, not an isolated K ablation. Validate
the same H for each K and report both accuracy and latency.
