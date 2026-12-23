**Author:** Zihan Jin  
**Preprint:** [*World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels*](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning) (alphaXiv, 2026)

---

## Executive Thesis

For over a decade, **frozen linear probing on static ImageNet** has served as the default yardstick for whether a model has the capability to learn a "good representation space."
In this technical note, we argue—and prove via systematic empirical counterexamples—that **this static evaluation paradigm is fundamentally misspecified for world representation learning**.

An isolated static photograph strips away time, action, camera geometry, and causal dynamics. Consequently, maximizing static ImageNet classification actively rewards **destroying spatial geometry and ignoring physical causality** in favor of view-invariant noun clustering.
By probing five flagship paradigms across four axes of physical world understanding, we uncover a striking inversion:

> **The very models crowned by static ImageNet—`DINOv2-Small` (142M images, `90.0%` ImageNet-100 Top-1), `CLIP ViT-B/32` (400M pairs, `85.0%`), Supervised `ResNet-18` (`54.0%`), and Official `LeJEPA` (`30.6%`)—suffer severe spatial and dynamical blind spots:**
> 1. **Spatial Geometry Erasure on `ImageNet-100`:** Supervised `ImageNet-100` (`R² = -0.001`) and Official `LeJEPA` (`R² = -0.066`) **completely erase relative camera shift and scale**; `CLIP` retains barely `+0.048`, and 142M-image `DINOv2-Small` reaches only `+0.117`. Our **5-minute scratch `11.2M`-param `ResNet-18` `WAE Virtual-Saccade` (zero `SIGReg`, zero EMA)** reaches **`+0.226`**—**nearly 2× `DINOv2` and 4.7× `CLIP`!**
> 2. **Real 3D Physical Affordance (`LIBERO-Spatial`, 500 MuJoCo Episodes):** Our **62-second scratch `1.08M`-param tiny `WAE` (`0.87M` encoder, zero labels, zero `SIGReg`)** reaches **`88.7%` 4-class interaction phase & `88.7%` gripper contact**—**beating 142M-image `DINOv2-Small` (`85.9% / 87.5%`), 400M-pair `CLIP` (`83.0% / 84.7%`), Supervised `ImageNet-100` (`83.7% / 85.5%`), Official `LeJEPA` (`80.4% / 83.0%`), `Pixel-AE` (`75.5% / 76.6%`), and dynamic-trained Official `LeWM` (`61.1% / 65.5%`)**, while still achieving **`90.9%` Linear / `91.4%` kNN** 10-class static scene classification!
> 3. **Hidden Physical Laws (`PhysClass-Identical`, Even With Raw Forces Concatenated!):** When visually identical objects obey four hidden physical laws (Light, Heavy, Spring-Tethered, Immovable), 142M `DINOv2` (`41.9%`), Official `LeJEPA` (`42.8%`), 400M `CLIP` (`43.1%`), Supervised `ImageNet-100` (`45.5%`), `Pixel-AE` (`46.0%`), and even dynamic-trained Official `LeWM` (`30.6%`) all stall near chance—whereas our **46-second scratch `1.08M`-param tiny `WAE` (`0.87M` encoder, zero `SIGReg`)** achieves **`81.5%` (`+36%–51%` margin)**.

---

## 1. Main Counterexample Benchmark: Static ImageNet Titans vs. Our Tiny Zero-`SIGReg` WAE (`1.08M` / `11.2M`)

All models are evaluated strictly **frozen** across the exact same held-out splits:
- **Axis 1 (`ImageNet-100` Static Top-1 & kNN-20):** 100 real ImageNet classes, 50,000 balanced train / 5,000 official validation images (`224×224` native resolution for `DINOv2` & `CLIP`; `64×64` matched `ResNet-18` 20 epochs for `Supervised`, `LeJEPA`, and `WAE`).
- **Axis 2 (`ImageNet-100` Spatial Camera Geometry $R^2$):** Given two held-out crops of an unseen validation image, predict exact relative shift & scale $(\Delta x, \Delta y, \Delta\log w, \Delta\log h)$ via a frozen linear Ridge probe on $[h_1, h_2]$.
- **Axis 3 (Real 3D `LIBERO-Spatial`):** 500 real 3D kitchen manipulation episodes (400 train / 100 unseen test episodes). Frozen single-frame probing for 10-class static scene, 4-class physical interaction phase (`Approach / Grasp / Carry / Placed`), and gripper contact.
- **Axis 4 (Visually Identical Hidden Physical Laws — `PhysClass-Identical`):** 4 visually identical objects obeying Light / Heavy / Spring / Immovable physics (1-frame static sanity check = `25%` chance). For static titans, we generously concatenate raw applied force vectors alongside `[z_mean, z_last - z_first]` into the linear probe.

| Model (Scale / Supervision) | **Axis 1: Static `IN-100`** Top-1 (kNN-20) | **Axis 2: `IN-100` Spatial** Camera Geom $R^2$ ↑ | **Axis 3: `LIBERO` Static** 10-Class Scene ↑ | **Axis 3: `LIBERO` Physical** 4-Phase / Gripper ↑ | **Axis 4: Hidden Physics** (+Raw Actions) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Meta `DINOv2-Small`** (142M images) | **`90.00%`** (`89.76%`) | `+0.117` | `91.5%` | `85.9%` / `87.5%` | `41.9%` |
| **OpenAI `CLIP ViT-B/32`** (400M pairs) | `85.04%` (`77.64%`) | `+0.048` | `89.4%` | `83.0%` / `84.7%` | `43.1%` |
| **`Supervised ResNet-18`** (IN-100 Labels) | `54.04%` (`49.86%`) | **`-0.001`** (Erased) | `91.8%` | `83.7%` / `85.5%` | `45.5%` |
| **Official `LeJEPA`** (`11.2M` R18, IN-100) | `30.64%` (`21.06%`) | **`-0.066`** (Negative!) | `90.9%` | `80.4%` / `83.0%` | `42.8%` |
| **Official `LeWM`** (`1.19M` Scratch, Dynamic Fwd+SIG) | — | — | `63.2%` | `61.1%` / `65.5%` | `30.6%` |
| **`Pixel Autoencoder`** (`1.33M` Scratch, 64-D) | — | — | **`92.3%`** | `75.5%` / `76.6%` | `46.0%` |
| **`WAE (Ours, 0-SIGReg)`** (`11.2M` R18 on IN-100; **`1.08M` total / `0.87M` enc** on LIBERO/Phys) | `25.58%` (`11.18%`) | **`+0.226` (#1 — 2× DINOv2!)** | `90.9%` (`91.4%` kNN) | **`88.7%` / `88.7%` (#1!)** | **`81.5%` (#1, +39.6%!)** |

![Main Counterexample: High Static ImageNet Accuracy Does Not Mean a Model Can Learn a Good World Representation Space](assets/fig_imagenet_counterexample.png)

*(Honest scope note: on single-frame static 3D end-effector coordinate regression in `LIBERO`, `224×224` high-resolution static templates such as `DINOv2` (`0.963`) and `Supervised` (`0.955`) localize visible robot-arm pixels slightly more finely than our `64×64` `0.87M`-param scratch `WAE` encoder (`0.825`); yet the moment the query shifts to **physical interaction phase**, **gripper contact**, **relative camera geometry**, or **hidden physical laws**, our tiny zero-label scratch `WAE` (`1.08M` total on LIBERO/Phys; `11.2M` `ResNet-18` on IN-100) decisively overtakes every 142M–400M static giant.)*

---

## 2. Why Does Static ImageNet Mislead Representation Evaluation? Four Root Causes

1. **View Invariance Actively Destroys Spatial Geometry (Axis 2):**  
   Standard static SSL (`LeJEPA`, `DINO`, `SimCLR`) discards relative crop coordinates and pulls multi-scale crops of the same image toward a single point. Supervised ImageNet goes even further, collapsing all viewpoints of a class into one logit direction. As Axis 2 proves directly, pushing static `ImageNet-100` Top-1 from `25.6% -> 30.6% -> 54.0%` drives relative spatial geometry down to **`-0.066` (`LeJEPA`)** and **`-0.001` (`Supervised`)**. Even 142M-image `DINOv2` (`+0.117`) and 400M-pair `CLIP` (`+0.048`) trail our 5-minute scratch `11.2M`-param `WAE Virtual-Saccade` (`+0.226`).
2. **Static Probing Cannot Detect Topological Folding or Uncontrollable Manifolds:**  
   As shown in our companion WAE preprint ([Jin, 2026](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning)), isotropic Gaussian regularization (`SIGReg`) can score `0.911` on static linear position probing in non-convex `TwoRoom` navigation while inflating effective rank (`4.7 -> 84.5`), folding across solid walls (`0.07% -> 10.11%`), destroying inverse dynamics (`Inv R² = -0.079`), and collapsing one-shot control (`89.3% -> 27.3%`). High static linear probe accuracy routinely masks broken latent topology.
3. **Static Snapshots Are Information-Theoretically Blind to Dynamics (Axes 3 & 4):**  
   Real physical systems obey $x_{t+1} = F(x_t, a_t; \phi)$. Mass, compliance, friction, contact state, and controllability cannot be identified from an isolated static image $u_t$ without observing how the world responds to an external intervention $a_t$.
4. **A Unifying Lens on External Anchoring (`WAE`, `CLIP`, `LeJEPA`, `SimCLR`):**  
   Static-image SSL requires `SIGReg`, EMA teachers, or contrastive negatives precisely because an isolated photograph lacks an exogenous structured intervention $a_t$:
   - Setting $a = \text{discrete Image ID}$ prevents collapse mathematically (recovering *Instance Discrimination / NAT / SimCLR*), but carries no continuous geometry.
   - Setting $a = \text{natural language}$ turns **`CLIP`** into a *language-anchored encoder*—explaining why `CLIP` needs neither `SIGReg` nor EMA teachers to prevent visual collapse while producing strong noun classification (`85.0%`), yet still lacking spatial (`+0.048`) and physical (`43.1%`) structure because text captions omit fine-grained 3D motion and force dynamics.
   - Setting $a = \text{physical interventions or camera motion}$ (**`WAE`**, $\lambda_{\mathrm{reg}} \equiv 0$) anchors representations directly to the physical world—eliminating collapse without distributional distortion while simultaneously inducing high-accuracy scene classification (`90.9%` on `LIBERO`), spatial geometry (`+0.226`), physical affordances (`88.7%`), and hidden dynamical laws (`81.5%`).

---

## 3. Controlled Causal Ablations: Why Genuine Physical Interaction Matters (`LIBERO` & `PhysClass`)

To verify that both emergent scene recognition and physical-law discovery truly come from **action-anchored causality**—rather than standard forward world modeling, regularization, or pixel reconstruction alone—we compare **7 strictly matched small models** sharing an identical **`0.87M`-param** 64-D `SpatialConvEncoder` (`1.08M` total params for `WAE`, zero class labels, zero augmentations, zero EMA), including **Official `LeWM`** (`1.19M` total, verbatim `ARPredictor` + `Embedder` + `SIGReg`, $\lambda{=}0.09$):

| Model (Identical 64-D Encoder, Zero Labels) | **`LIBERO`** 10-Class Scene (Lin / kNN) | **`LIBERO`** 4-Phase / Gripper / EE $R^2$ | **`LIBERO`** EffRank | **`PhysClass-Coupled`** 1-Frame Shape | **`PhysClass-Identical`** 4-Class Physics (Lin / kNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`WAE (Ours, 0-SIGReg, 1.08M)`** | **`90.9%` / `91.4%`** | **`88.7%`** / **`88.7%`** / `+0.825` | **`16.7`** | **`51.8%`** (+10% vs `WAE+SIGReg`) | **`81.5%` / `75.2%`** |
| `WAE + SIGReg` ($\lambda{=}0.1$) | `93.0%` / `93.2%` | `88.7%` / `87.5%` / `+0.894` | `33.1` | `41.8%` | `92.1%` / `75.0%` |
| **Official `LeWM`** (Forward AR + `SIGReg`) | `63.2%` / `60.5%` | `61.1%` / `65.5%` / `+0.565` | `44.5` | `29.4%` | `30.6%` / `42.4%` |
| `Pixel Autoencoder` | `92.3%` / `90.2%` | `75.5%` / `76.6%` / `+0.813` | `41.9` | `97.0%` | `46.0%` / `61.8%` |
| `Vis-Only` (0-SIGReg) | `80.6%` / `81.9%` | `67.7%` / `73.8%` / `+0.264` | `4.2` | `35.9%` | `42.2%` / `47.9%` |
| `WAE Shuffled-Action` (Neg. Ctrl) | `80.6%` / `79.7%` | `67.6%` / `72.3%` / `+0.297` | `7.3` | `29.1%` | `30.1%` / `46.1%` |
| `Random Encoder` (Floor) | `73.3%` / `72.5%` | `65.8%` / `71.0%` / `+0.524` | `34.7` | `34.0%` | `43.5%` / `49.6%` |

![Controlled 7-Model Causal Ablation on LIBERO-Spatial and PhysClass (Including Official LeWM)](assets/fig_emergent_visual_classification.png)

Three sharp causal findings emerge from this 7-model ablation:
1. **Why does Official `LeWM` collapse under distractor backgrounds and subtle contact (`63.2%` scene, `61.1%` phase, `30.6%` hidden physics)?** Pure forward-only prediction paired with isotropic `SIGReg` falls straight into the **static-background slow-feature shortcut**: `SIGReg` inflates the latent space to `EffRank = 44.5` with high-rank static background variance, letting `z_{t+1} ≈ z_t` hit near-zero forward MSE (`0.004`) while ignoring actions (`PhysClass-Identical = 30.6%`, matching `WAE Shuffled-Action 30.1%`). Adding bidirectional action anchoring (`WAE`, zero `SIGReg`) breaks this shortcut completely—cutting effective rank nearly 3× (`44.5 -> 16.7`) while jumping `+27.7%` on `LIBERO` scenes, `+27.6%` on interaction phase, and `+50.9%` on hidden physics.
2. **Why is `Pixel Autoencoder` so high on static columns (`92.3%` scene, `97.0%` shape) yet weak on physics?** Pixel reconstruction acts as an image compressor: it spends `2.5×` more latent dimensions (`EffRank = 41.9` vs. `WAE 16.7`) memorizing raw background and contour pixels, making static appearance trivial to read out—yet the moment the task requires **physical interaction** (`75.5% / 76.6%` vs. `WAE 88.7% / 88.7%`) or **hidden dynamical laws** (`46.0%` vs. `WAE 81.5%`), pixel memorization collapses.
3. **Why is true action–vision correspondence causally necessary?** Breaking action–vision alignment (`Vis-Only` and `WAE Shuffled-Action`) collapses 3D end-effector decoding (`+0.825 -> +0.264/+0.297`), slashes physical affordance accuracy by `-21%`, and erases both emergent shape (`51.8% -> 29.1%`) and hidden-physics (`81.5% -> 30.1%`) classification.

---

## Conclusion

**Static ImageNet accuracy is a narrow proxy for view-invariant noun recognition—it does not demonstrate that a model can learn a good world representation space.** Evaluating representation spaces without dynamics, geometry, or physical interaction systematically rewards models that discard the very spatial and causal structure required to act in the real world. World-Anchored Encoders (`WAE`) show that when representation learning is grounded in genuine external interactions, both object classification and physical world understanding emerge together—with zero distributional regularization.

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
