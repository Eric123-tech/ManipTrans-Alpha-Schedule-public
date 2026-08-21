# ManipTrans Alpha Schedule

A research-code snapshot of a success-rate-driven **alpha schedule** for the
CVAE teacher-deployment stage in ManipTrans. The schedule gradually removes the
privileged residual latent as the policy becomes reliable, leaving a policy that
uses only deployable observations.

This public snapshot is based on the `mm260416a` branch at commit `33c6cd6`.

## Alpha schedule

During the `teacher_deploy` stage, the policy combines two latent variables:

```text
deployable observations ──> z_basic ──┐
                                      ├──> z_total ──> action decoder
privileged observations ──> z_extra ──┘
                              × alpha
```

The latent passed to the decoder is

```text
z_total = z_basic + alpha * z_extra
```

Here, `alpha = 1` uses the complete teacher latent, while `alpha = 0` produces
the pure deployable path `z_total = z_basic`.

The `mm260416a` configuration uses task success rate `s`, thresholds
`s_start = 0.50` and `s_full = 0.60`, and a cosine transition:

```text
alpha_candidate(s) = 1                                      if s < 0.50
alpha_candidate(s) = 0.5 * (1 + cos(pi * p))                if 0.50 <= s < 0.60
alpha_candidate(s) = 0                                      if s >= 0.60

p = clip((s - 0.50) / (0.60 - 0.50), 0, 1)
```

At every epoch, the applied value is updated with

```text
alpha_t = min(alpha_(t-1), alpha_candidate(s_t))
```

This makes the schedule monotonic: once privileged information has been
removed, a later success-rate drop cannot add it back. A linear transition is
also implemented, but cosine is selected in this snapshot.

The implementation also:

- updates alpha from the training success statistic once per epoch;
- synchronizes alpha into the CVAE policy network;
- stores alpha in checkpoints so resumed training keeps the same schedule;
- logs alpha, success rate, and the pure-basic state for diagnostics; and
- skips the privileged posterior path at inference once `alpha` reaches zero.

## Relevant code

- [`lib/rl/agent.py`](lib/rl/agent.py): thresholds, cosine/linear schedule,
  monotonic update, logging, and checkpoint state.
- [`lib/rl/res_models.py`](lib/rl/res_models.py): applies
  `z_basic + alpha * z_extra` during teacher deployment.
- [`lib/rl/base.py`](lib/rl/base.py): training diagnostics and alpha-aware
  checkpoint naming.
- [`lib/rl/network_builder_bih_cvae.py`](lib/rl/network_builder_bih_cvae.py):
  bimanual CVAE policy components used by the staged training pipeline.

## Repository scope

This repository is intended to document the implemented research pipeline. It
does not include datasets, Isaac Gym binaries, robot/object assets, checkpoints,
model weights, generated rollouts, videos, training runs, or private experiment
notes. Those dependencies must be obtained separately under their respective
licenses. The snapshot is therefore not presented as a standalone reproduction
package.

## Acknowledgements and license

This work builds on the official
[ManipTrans](https://github.com/ManipTrans/ManipTrans) project. The original
attribution is retained, and this derivative source snapshot is released under
the included [GPL-3.0 license](LICENSE).
