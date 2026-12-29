**Author:** Zihan Jin  
**Paper:** [*World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels*](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning) (alphaXiv, 2026)  
**Project page:** [World-Anchored Encoders](https://zihan-zoe.github.io/World-Anchored-Encoders/) (code coming soon)

---

## The short version

**Many scientific experiments, like robots, have a quantity that is applied from outside and that the model cannot change.** Robots have actions, cells have gene perturbations, neurons have stimuli, the atmosphere has sunlight, and fluids have body forces. World-Anchored Encoders (WAE) anchor the encoder to that quantity, which prevents representation collapse with no `SIGReg`, no EMA teacher, and no pixel decoder. The same recipe trains in minutes on one GPU on real data from five scientific fields, and is compared head to head with each field's official baselines.

## From robots to science: the same problem

Experimental systems across fields can mostly be written with one causal structure:

$$x_{t+1} = F(x_t, a_t;\ \varphi), \qquad u_t = g(x_t, \varepsilon_t)$$

A hidden physical state $x_t$ evolves under an external intervention $a_t$, $\varphi$ holds unknown parameters (mass, viscosity, ...), and all we see are noisy measurements $u_t$.

A JEPA-style world model that learns $F$ in latent space runs into collapse: map every observation to the same point and the prediction error is zero. The usual fix is a distributional regularizer such as `SIGReg`, which pushes latent space toward an isotropic Gaussian. But real physical state spaces are often low-dimensional and non-convex: a walled room, a pendulum's phase portrait, a linear track in the hippocampus. Stretching them into a Gaussian ball distorts their structure (see [this post](post.html?slug=sigreg-tworoom-folding) for TwoRoom).

WAE takes a different route: **instead of prescribing the shape of latent space, it requires latent space to explain the external intervention.** The intervention is applied by the experimenter and recorded by the instrument, so the encoder cannot make it constant, and the collapsed solution no longer works.

| Field | Observation $u_t$ | External anchor $a_t$ |
| :--- | :--- | :--- |
| Classical mechanics | Raw RGB video | Applied force / control action |
| Virtual cell | Perturb-seq single-cell expression | ESM2 protein embedding of the perturbed gene |
| Neuroscience | Spikes, two-photon calcium | Behavioral kinematics, visual stimuli |
| Global weather | ERA5 reanalysis | Top-of-atmosphere solar insolation, orography |
| 2D turbulence | Navier–Stokes vorticity | Body forcing field |

## One model, four scientific questions

WAE interleaves observation latents and interventions into one sequence $[z_0, a_0, z_1, a_1, \dots]$ and trains a bidirectional Transformer to fill in masked positions. What is masked decides the question:

1. **Forward / counterfactual:** mask future states. "If this perturbation is applied, what happens?"
2. **Hindcast:** mask past states. "What did the system look like before?"
3. **Infilling:** mask intermediate states and interventions, to repair missing measurements; on a robot this is one-shot planning.
4. **Inverse discovery:** mask all interventions. "Which intervention caused these changes?"

The fourth is especially valuable in science: inferring which gene was perturbed from an expression profile, or recovering an unknown force from a vorticity field.

Training has two steps: an **intervention-first** warm start, in which the encoder first learns to explain the intervention and identify hidden parameters, followed by **joint bidirectional masking**, which learns all four questions together.

## What we see in five fields

### 1. Classical mechanics: phase portraits and Newton's law from pixels

![Raw-pixel pendulum and Duffing oscillator: SIGReg scatters the 2D phase portrait over 32–46 dimensions; WAE recovers a clean 2D phase portrait](assets/wae_phase_space.png)

- **Phase portraits:** On raw videos of a pendulum and a Duffing oscillator, WAE's top two principal components hold over 90% of the variance, and SINDy fits the equations with R² 0.79 / 0.88; `SIGReg` reaches only 0.10–0.34.
- **F = ma:** On a pushing task where mass is never shown, fixing the history and sweeping counterfactual forces, WAE's predicted acceleration is linear in force with slope close to $1/m$, including for unseen masses (ID R² 0.915).
- **Causality:** Intervening directly along the $1/m$ direction in latent space gives a response 6.8× more selective than other directions.

### 2. Virtual cell: 76 seconds of training, and inverse gene discovery

On the Norman 2019 Perturb-seq data (110k K562 cells), WAE uses frozen ESM2 protein embeddings as the gene anchor:

- It trains in 76 seconds on one GPU, 37× faster than official GEARS.
- It beats GEARS by 0.141 in DE20 Δr and also outperforms CPA and Arc STATE. The In-Context variant has the lowest MSE of all methods, 0.0957.
- On the hardest combinations, where both genes are unseen, its error is about half that of GEARS.
- **Inverse discovery:** from the expression change alone, it finds the perturbed target among 233 candidate genes with Recall@10 of 54.6%, which a forward-only model cannot do.

![Perturb-seq: transcriptional PCA of unseen perturbations, top-20 DE genes on the hardest combination ETS2+PRTG, gene-program heatmap over 16 combinations](assets/wae_virtual_cell.png)

### 3. Neuroscience: the ideal neural manifold, plus bidirectional dynamics

- When a rat runs a linear track, the ideal hippocampal CA1 manifold is a two-branch trajectory with position increasing monotonically and left and right runs kept apart. WAE recovers this structure, with mean decoding R² of 0.761 over 4 rats against 0.718 for official CEBRA-Behavior.
- On macaque Area 2 reaching, position R² is 0.300 higher than CEBRA's. On Allen V1 two-photon calcium imaging, WAE also exceeds CEBRA.
- The same model also forecasts neural activity (R² 0.729), retrodicts it (0.738), and fills in motion artifacts (0.815).

![Top: 3D hippocampal manifold on held-out rat CA1 data; WAE (R² 0.93) separates rightward (warm) and leftward (cool) runs into two clean branches, ahead of raw PCA (0.59) and official CEBRA-Behavior (0.83). Bottom: forward forecast, past retrodiction, and gap infilling on macaque Area 2](assets/wae_neuroscience.png)

### 4. Global weather: the sun is the best anchor

Solar insolation can be computed exactly from astronomy, which makes it an ideal external intervention.

- On ERA5 (5.625°), WAE's global 2 m temperature beats official ClimaX and ClimODE at every lead time, with 15–22% lower RMSE.
- **Hindcast:** going back 24 hours is stable, with error 403.5; integrating ClimODE backward blows up to 6×10⁵.
- **Counterfactual:** holding the initial atmosphere fixed and swapping day and night for 12 hours, sunlit continents warm by about 5 K, darkened continents cool, and oceans barely move. The model learns the land–sea difference in thermal inertia on its own.

![ERA5: +24 h global 2 m temperature forecast, −24 h z500 hindcast, and a 12 h day–night solar swap counterfactual](assets/wae_weather.png)

### 5. 2D turbulence: one bidirectional model ties two FNOs

- A single WAE that does both forward and backward prediction ties two separately trained official FNOs (forward 0.198 vs. 0.197, backward 0.225 vs. 0.224) and has 33% lower error than U-Net.
- **Inverse discovery:** it recovers an unknown Kolmogorov forcing field in one forward pass with R² 0.994; replaying it through an exact RK4 spectral solver reproduces the flow.
- As the hidden viscosity ν grows, the gap in difficulty between forward and backward prediction widens monotonically to 40%, an empirical measurement of the thermodynamic arrow of time.

![2D Navier–Stokes: bidirectional hindcast and forecast, one-pass inferred forcing, RK4 solver replay, and the arrow of time across viscosity](assets/wae_fluid.png)

## Toward one model for five fields

If all five fields can be written in the same $(z_t, a_t)$ grammar, can one model learn them all? **Omni-WAE** has a 15.8M-parameter shared core with no domain IDs and learns all five fields at once:

- It is 3.7× smaller in total than five separate models.
- It shows positive transfer on virtual cells and noisy neural dynamics.
- The subspaces shared across fields overlap 4.6–5.0× more than a random baseline.
- With the core 100% frozen and one field held out, training only a small head improves unseen inverse problems by up to 9.6× over an equally frozen random core, which shows the core stores structure that can be reused across fields.

![Omni-WAE: one core vs. five separate models, frozen-core leave-one-domain-out transfer, the boundary on exact differential laws, and the cross-domain shared subspace](assets/wae_omni.png)

## Limitations

- **It needs a measurable external intervention.** For a system that can only be observed passively, with no recorded driving signal, WAE has no anchor.
- **The frozen core has a boundary.** With the core frozen and only small adapters trained, neuroscience and virtual cells transfer well; but on tasks that require exact physical equations (fluid forward prediction, F = ma), the frozen core falls clearly behind training from scratch, and on F = ma it learns nothing at all (panel c above). These tasks need the core to be unfrozen and trained.
- **On fluids it ties rather than wins.** The advantage is one model doing forward, backward, and inverse prediction.
- **The weather experiments use a low-resolution setting** (5.625°, about 600 km per cell, the same test setting as ClimaX and ClimODE). Operational forecasts and leading AI weather models work at resolutions more than ten times finer, and whether WAE scales to them has not been tested.
- **Code is not yet released**; the numbers in this post come from the preview on the project page.

## Closing

Preventing collapse does not require prescribing the shape of latent space. As long as a system has an intervention applied from outside and faithfully recorded, it can anchor the representation and let latent space take the shape the system actually has. That holds for robots, and for cells, neurons, the atmosphere, and fluids.

For how WAE behaves on image representations (why a high ImageNet score does not mean a good world representation), see [this post](post.html?slug=wae-image-classification).

---

## Citation

```bibtex
@misc{2612.world-anchored-physical-representation-learning,
  title={World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels},
  author={Zihan Jin},
  year={2026},
  publisher={alphaXiv},
  url={https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning},
}
```

The related video–action joint prediction backbone:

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
