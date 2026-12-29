**Author:** Zihan Jin  
**Related papers:** WAE Technical Report (arXiv, coming soon) · [*VAJP: A Masked Video–Action JEPA for Millisecond Control and Physical Adaptation*](https://arxiv.org/abs/2612.29977) (arXiv:2612.29977)

---

## The short version

**A representation from which a linear probe reads position with R² 0.947 can still plan at only 54%.** On TwoRoom, a two-room navigation task, adding the distributional regularizer `SIGReg` to a world model places states on opposite sides of the wall next to each other in latent space. What actually breaks planning, though, is that the model can no longer tell which action was taken at each step. Worse, the problem is invisible with short training windows.

## Background: why add SIGReg

JEPA-style world models predict the future in latent space instead of reconstructing pixels. They share an old problem: when the prediction targets come from the model's own encoder, mapping every frame to the same point drives the prediction error to zero. That is collapse.

`SIGReg`, introduced with [LeJEPA](https://arxiv.org/abs/2511.08544), is a clean fix: it pushes the latent distribution toward an isotropic Gaussian, which rules collapse out. World models such as [LeWM](https://arxiv.org/abs/2603.19312) follow the same idea. Our default assumption was that an anti-collapse regularizer would, at worst, waste a little capacity.

## First anomaly: a good probe, poor planning

TwoRoom is a pixel navigation task: two rooms separated by a wall with a single narrow doorway. We use the same encoder, the same Transformer, and the same 300 trajectories, and flip one switch: with or without `SIGReg`.

| | With SIGReg | Without (WAE) |
| :--- | :---: | :---: |
| Linear-probe position R² | 0.947 | 0.994 |
| 1-Shot planning success | **54%** | **92%** |
| CEM planning success | 56% | 88% |

From the first row alone, the two representations look similar. Yet planning success differs by almost a factor of two.

Our first suspect was the planner, so we swapped the readout from masked tokens with CEM to flow matching with a 6-step ODE. The gap did not go away: 1-Shot reached only 26% with SIGReg against 66% for WAE. The result survives a change of planner, so the problem lies in the representation itself.

## Diagnosis: draw the latent space

| | With SIGReg | Without (WAE) |
| :--- | :---: | :---: |
| Effective rank | 41.6 | 4.9 |
| Position R² from the top two PCs | 0.07 | 0.76 |
| Cross-wall folding | 8.6% | 0.0% |

![TwoRoom latent geometry. Top row: with SIGReg; bottom row: WAE. Columns: top two principal components colored by true position, singular spectrum, channel correlation matrix](assets/wae_tworoom_geometry.png)

- **Effective rank:** The true state of the environment is a 2D position. WAE settles at 4.9; SIGReg stretches it to 41.6.
- **PCA:** For WAE, the top two principal components are already a map of the two rooms. For SIGReg they carry almost no position information (R² 0.07); position is spread over dozens of directions. A linear probe can add those directions back up, which is why the probe R² stays high.
- **Cross-wall folding:** For each state, take its 15 nearest neighbors in latent space and count how many lie on the other side of the wall. SIGReg: 8.6%. WAE: 0.

## What actually breaks

Folding is easy to see, but it is not the whole story. We looked at a more direct quantity, **inverse-dynamics R²**: given two consecutive latent states, can the action between them be read out?

| | With SIGReg | Without (WAE) |
| :--- | :---: | :---: |
| Inverse-dynamics R² | **0.04** | **0.68** |

With SIGReg, position survives in the representation, but what the action changed is almost gone. Planning depends on exactly that: reading out an action in one forward pass, or searching over actions with CEM, both need movement in latent space to correspond to actions.

Our intuition: SIGReg asks every direction to carry similar variance. In this environment only two degrees of freedom are controlled by the action, so the remaining dozens of directions can only be filled with variation unrelated to control, and the action signal gets diluted.

## The pitfall: why we did not see it at first

The problem did not show up early on. Our first experiments used **short training windows** of 4 steps per sample. In that setting the SIGReg model looked perfectly healthy:

| Short window (T = 4) | With SIGReg |
| :--- | :---: |
| Effective rank | 7.5 |
| Probe R² | 0.991 |
| Cross-wall folding | 0.07% |
| 1-Shot / CEM success | 94% / 98% |

With short windows, SIGReg did not stretch the dimensions and the geometry stayed clean. Only after we switched to **training on full trajectories** did the effective rank jump to 41.6 and the problem appear.

## The trade-off we make now

- **The issue is not regularization as such, but the choice of anchor.** SIGReg prescribes a shape for latent space (an isotropic Gaussian), while the true state space of TwoRoom is a walled, roughly 2D, non-convex region. WAE prescribes no shape and prevents collapse with the actions actually executed instead. Actions are measured outside the model, so the encoder cannot make them constant, and latent space is free to take the shape the environment actually has.
- **Evaluate in closed loop.** A probe R² answers whether the information is still there, not whether it is arranged correctly or usable for control.

## A checklist for readers

If you train a world model with an anti-collapse regularizer, look at four things beyond the linear probe:

1. whether the effective rank far exceeds the environment's true degrees of freedom;
2. whether the top principal components read out the state directly;
3. whether nearest neighbors in latent space cross obstacles;
4. whether inverse dynamics can read out the action, and closed-loop planning success.

Check all of them at **your final training window length**. Fine on short windows does not mean fine on long trajectories.

## Limitations

- All numbers in this post come from a single seed (seed 42) on a single environment. We see a consistent trend on a robot benchmark, but have not systematically repeated this on more navigation environments.
- Why longer trajectories make SIGReg's effective rank jump is, for now, intuition rather than a full explanation.

---

## Citation

```bibtex
@misc{jin2026vajp,
  title={ {VAJP}: A Masked Video-Action {JEPA} for Millisecond Control and Physical Adaptation},
  author={Zihan Jin and Dongze Ye and Shawn Li and Yuehan Qin and Defu Cao and Yue Zhao},
  year={2026},
  eprint={2612.29977},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.29977}
}
```
