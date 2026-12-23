**Author:** Zihan Jin  
**Preprint:** [*World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels*](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning) (alphaXiv, 2026)

---

## Executive Thesis

For over a decade, **frozen linear probing on static ImageNet** has served as the default yardstick for whether a model has the capability to learn a good representation space.
In this note, we show through systematic empirical counterexamples that **high static ImageNet accuracy does not mean a model can learn a good world representation space**.

An isolated static photograph strips away time, action, camera geometry, and physical causality. Optimizing static classification therefore rewards view-invariant noun clustering at the expense of spatial geometry and controllable dynamics. We organize the evidence around three core points:

1. **Static ImageNet objectives and regularizers actively erase spatial geometry.**
2. **Static linear probing cannot detect topological folding, action blindness, or uncontrollable manifolds.**
3. **External anchoring provides a unifying theory** connecting `SimCLR`, `CLIP`, and `WAE`—explaining why grounding representations in physical interactions yields both object recognition and physical dynamics without distributional regularizers.

> **What is `WAE` (World-Anchored Encoder)?**  
> Introduced in our companion preprint ([Jin, 2026](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning)), `WAE` is a decoder-free world-modeling framework that prevents representation collapse purely by predicting and conditioning on **immutable external actions**—with **zero distributional regularization (`SIGReg` = 0)**, **zero EMA teachers**, and **zero class labels**. In all experiments below, `WAE` is a small model trained from scratch: an **`11.2M`-param `ResNet-18`** on `ImageNet-100` (5 min on one GPU), and a **`1.08M`-param** model (**`0.87M`** visual encoder) on 3D `LIBERO-Spatial` and `PhysClass` (46–62 s on one GPU).

---

## 1. Static ImageNet Objectives and Regularizers Erase Spatial Geometry

Standard static self-supervised learning (`LeJEPA`, `DINO`, `SimCLR`) drops relative crop coordinates and pulls multi-scale views of an image toward one point, while relying on isotropic Gaussian regularization (`SIGReg`) or EMA momentum to avoid collapse. Supervised ImageNet pushes even harder, collapsing every viewpoint of a class onto a single logit direction.

To test what this does to spatial geometry, we evaluate five flagship models—all strictly **frozen**—on the exact same held-out `ImageNet-100` split (`50,000` balanced train / `5,000` validation) and also probe them on real 3D physical interaction (`LIBERO-Spatial`) and visually identical hidden physical laws (`PhysClass-Identical`):

- **Axis 1 (`ImageNet-100` Static Classification):** Frozen Linear Top-1 and kNN-20 across 100 real ImageNet classes (`224×224` native resolution for `DINOv2` & `CLIP`; matched `64×64` `ResNet-18`, 20 epochs for `Supervised`, `LeJEPA`, and `WAE`).
- **Axis 2 (`ImageNet-100` Spatial Camera Geometry $R^2$):** Given two unseen crops of the same validation image, predict exact relative shift and scale $(\Delta x, \Delta y, \Delta\log w, \Delta\log h)$ via a frozen linear Ridge probe on $[h_1, h_2]$.
- **Axis 3 (Real 3D `LIBERO-Spatial`):** 500 kitchen manipulation episodes (400 train / 100 held-out test). Frozen single-frame probing for 10-class static scene, 4-class interaction phase (`Approach / Grasp / Carry / Placed`), and gripper contact.
- **Axis 4 (Hidden Physical Laws — `PhysClass-Identical`):** 4 visually identical objects obeying Light, Heavy, Spring-Tethered, or Immovable dynamics (`25%` 1-frame chance). To be maximally generous to static encoders, raw applied force vectors are concatenated directly into their linear probe.

| Model (Training Data / Size) | **Axis 1: Static `IN-100`** Top-1 (kNN-20) | **Axis 2: `IN-100` Spatial** Camera Geom $R^2$ ↑ | **Axis 3: `LIBERO` Static** 10-Class Scene ↑ | **Axis 3: `LIBERO` Physical** 4-Phase / Gripper ↑ | **Axis 4: Hidden Physics** (+Raw Actions) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Meta `DINOv2-Small`** (142M imgs, 22M) | **`90.00%`** (`89.76%`) | `+0.117` | `91.5%` | `85.9%` / `87.5%` | `41.9%` |
| **OpenAI `CLIP ViT-B/32`** (400M pairs, 88M) | `85.04%` (`77.64%`) | `+0.048` | `89.4%` | `83.0%` / `84.7%` | `43.1%` |
| **`Supervised ResNet-18`** (IN-100, 11.2M) | `54.04%` (`49.86%`) | **`-0.001`** (Erased) | `91.8%` | `83.7%` / `85.5%` | `45.5%` |
| **Official `LeJEPA`** (IN-100, 11.2M) | `30.64%` (`21.06%`) | **`-0.066`** (Negative) | `90.9%` | `80.4%` / `83.0%` | `42.8%` |
| **Official `LeWM`** (Dynamic, 1.26M) | — | — | `80.2%` | `64.9%` / `70.5%` | `40.0%` |
| **`Pixel Autoencoder`** (Dynamic, 1.33M) | — | — | **`92.3%`** | `75.5%` / `76.6%` | `46.0%` |
| **`WAE` (Ours, 0-`SIGReg`)** (11.2M / 1.08M) | `25.58%` (`11.18%`) | **`+0.226` (#1 — 2× DINOv2)** | `90.9%` (`91.4%` kNN) | **`88.7%` / `88.7%` (#1)** | **`81.5%` (#1, +36%–42%)** |

![Main Counterexample: High Static ImageNet Accuracy Does Not Mean a Model Can Learn a Good World Representation Space](assets/fig_imagenet_counterexample.png)

The inversion between Axis 1 and Axis 2 is unmistakable: pushing static `ImageNet-100` Top-1 upward with view invariance (`LeJEPA` `30.6%`) or class supervision (`Supervised` `54.0%`) drives relative camera geometry down to **`-0.066`** and **`-0.001`**—completely erasing spatial shift and scale. Even 400M-pair `CLIP` (`+0.048`) and 142M-image `DINOv2-Small` (`+0.117`) lose most of this spatial structure, whereas `WAE` trained solely with virtual camera saccades reaches **`+0.226`**—nearly **2× `DINOv2`** and **4.7× `CLIP`**.

*(Honest scope note: on single-frame 3D end-effector pixel regression in `LIBERO`, `224×224` pretrained templates like `DINOv2` (`0.963`) localize visible arm pixels slightly finer than `64×64` `WAE` (`0.825`); yet across camera geometry, interaction phase, gripper contact, and hidden physical laws, `WAE` overtakes every static giant.)*

---

## 2. Static Linear Probing Cannot Detect Topological Folding or Uncontrollable Manifolds

Even when a frozen representation scores above `90%` on a static linear probe, that score is blind to **whether the latent manifold is topologically intact, causally coupled to actions, or controllable**.

### 2.1 Topological Folding & Control Collapse (`TwoRoom`)
In our companion `WAE` preprint ([Jin, 2026](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning)) on non-convex `TwoRoom` visual navigation, adding isotropic `SIGReg` still yields **`0.911`** on static linear position probing. Yet inspecting the manifold reveals severe structural damage:
- Effective rank (in a 2D navigation task whose true intrinsic dimension is just `2`: $(x, y)$ position) inflates by `18×` (`4.7 -> 84.5`);
- Latent trajectories fold directly across solid walls (`0.07% -> 10.11%` barrier violations);
- Inverse dynamics collapse (`Inv R² = -0.079`);
- One-shot goal-conditioned planning drops over `3×` (`89.3% -> 27.3%`).

Static linear decodability sees none of this.

### 2.2 Physical Affordances, Hidden Dynamics, and 7-Model Causal Ablation (`LIBERO` & `PhysClass`)
The same blind spot appears on real 3D `LIBERO-Spatial` and `PhysClass`. Every static giant scores `89%–92%` on 10-class `LIBERO` static scenes, yet stalls near `42%–46%` on hidden physical laws (`PhysClass-Identical`)—even with raw forces handed directly to the probe.

To isolate causality cleanly, we compare **7 matched small models** sharing the exact same `0.87M`-param 64-D `SpatialConvEncoder` (zero class labels, zero augmentations, zero EMA), including the faithful official `LeWM` implementation (`encoder` + `BatchNorm1d` `projector` + causal `ARPredictor` + `BatchNorm1d` `pred_proj` + official `SIGReg`, $\lambda{=}0.09$, probing its stronger `backbone_h` layer):

| Model (Identical `0.87M` 64-D Encoder, Zero Labels) | **`LIBERO`** 10-Class Scene (Lin / kNN) | **`LIBERO`** 4-Phase / Gripper / EE $R^2$ | **`LIBERO`** EffRank | **`PhysClass-Coupled`** 1-Frame Shape | **`PhysClass-Identical`** 4-Class Physics (Lin / kNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`WAE` (Ours, 0-`SIGReg`)** | **`90.9%` / `91.4%`** | **`88.7%`** / **`88.7%`** / **`+0.825`** | **`16.7`** | **`51.8%`** (+22.7% vs `WAE+SIGReg`) | **`81.5%` / `75.2%`** |
| `WAE + Official SIGReg` ($\lambda{=}0.09$) | `90.8%` / `90.7%` | `88.0%` / `87.3%` / `+0.824` | `49.2` | `29.1%` | `39.0%` / `44.2%` |
| **Official `LeWM`** (Forward AR + `SIGReg`) | `80.2%` / `57.5%` | `64.9%` / `70.5%` / `+0.649` | `8.4` (`20.1` emb) | `36.0%` | `40.0%` / `46.0%` |
| `Pixel Autoencoder` | `92.3%` / `90.2%` | `75.5%` / `76.6%` / `+0.813` | `41.9` | `97.0%` | `46.0%` / `61.8%` |
| `Vis-Only` (0-`SIGReg`) | `80.6%` / `81.9%` | `67.7%` / `73.8%` / `+0.264` | `4.2` | `35.9%` | `42.2%` / `47.9%` |
| `WAE Shuffled-Action` (Neg. Ctrl) | `80.6%` / `79.7%` | `67.6%` / `72.3%` / `+0.297` | `7.3` | `29.1%` | `30.1%` / `46.1%` |
| `Random Encoder` (Floor) | `73.3%` / `72.5%` | `65.8%` / `71.0%` / `+0.524` | `34.7` | `34.0%` | `43.5%` / `49.6%` |

![Controlled 7-Model Causal Ablation on LIBERO-Spatial and PhysClass (Including Faithful Official LeWM)](assets/fig_emergent_visual_classification.png)

Four sharp causal lessons follow directly from Table 2:
1. **Adding Official `SIGReg` directly onto `WAE` hurts every single metric and wrecks physical discovery:** Under an exact single-variable toggle (`+ 0.09 × Official SIGReg` with identical Phase 1/2 schedule), effective rank triples from `16.7 -> 49.2` (filling the latent space with isotropic distractor noise), `LIBERO` drops across all five metrics (`90.8% / 90.7%`, `88.0% / 87.3%`), distractor-background shape emergence plunges **`-22.7%`** (`51.8% -> 29.1%`), and hidden-physics discovery plunges **`-42.5%`** (`81.5% -> 39.0%`).
2. **Forward-only world models + `SIGReg` (`Official LeWM`) suffer slow-feature action blindness:** Even with official `BatchNorm1d` `projector` and `pred_proj` properly included, forward MSE (`0.006`) is easily minimized by slow, action-insensitive features (`z_{t+1} ≈ z_t`). `LeWM` trails `WAE` by `-10.7%` Lin / `-33.9%` kNN on `LIBERO` scenes, `-23.8%` on interaction phase, `-15.8%` on emergent shape, and `-41.5%` on hidden physics.
3. **Static pixel memorization (`Pixel Autoencoder`, a standard pixel-reconstruction autoencoder with no actions or time) is not physical understanding:** Pixel reconstruction acts as an image compressor—spending `2.5×` more effective rank (`41.9` vs. `WAE 16.7`, where `LIBERO-Spatial`'s true physical state is ~10–15 DoF for the 7-DoF arm, gripper, and manipulated objects) memorizing raw background and contour pixels. That inflates static scores (`92.3%` scene, `97.0%` shape), yet collapses on physical interaction (`75.5% / 76.6%`) and hidden physics (`46.0%`).
4. **Genuine action–vision correspondence is causally essential:** Breaking action alignment (`Vis-Only` or `WAE Shuffled-Action`) collapses 3D end-effector decoding (`+0.825 -> +0.264/+0.297`), cuts affordance phase by `-21%`, and erases both emergent shape (`51.8% -> 29.1%`) and hidden physics (`81.5% -> 30.1%`).

---

## 3. A Unifying Theory of External Anchoring

Why do static-image encoders require `SIGReg`, EMA momentum teachers, or contrastive negatives at all? Because an isolated photograph $u_t$ contains no exogenous structured intervention $a_t$ living outside the encoder's parameter space. Without an external anchor, minimizing self-prediction loss trivially collapses every image to a constant vector.

Viewing representation learning through the physical transition $x_{t+1} = F(x_t, a_t; \phi)$ unifies seemingly separate paradigms by their choice of **external anchor $a$**:

| Paradigm | External Anchor $a$ | Needs `SIGReg` / EMA? | What Structure Emerges? | Blind Spot |
| :--- | :--- | :---: | :--- | :--- |
| **`LeJEPA` / `DINO`** | None (static multi-crop) | Yes (`SIGReg` / EMA) | View-invariant object clusters | Erases spatial geometry & dynamics |
| **Instance Disc. / `SimCLR`** | Discrete Image ID | Negatives / temp | Instance separation | No continuous spatial or physical metric |
| **`CLIP`** | Natural Language | **No** | Strong semantic nouns (`85.0%`) | Captions omit 3D motion & force laws (`+0.048` geom, `43.1%` physics) |
| **`WAE` (Ours)** | Physical Interventions / Camera Motion | **No ($\lambda_{\mathrm{reg}} \equiv 0$)** | Compact geometry (`+0.226`), scenes (`90.9%`), affordances (`88.7%`), hidden laws (`81.5%`) | Requires interactive / dynamic observation |

Notice in particular that **`CLIP` is naturally a language-anchored encoder**: because text embeddings sit outside the visual encoder's parameter space as an immutable external target, `CLIP` prevents visual collapse without `SIGReg` or EMA teachers—the exact same anti-collapse principle that powers `WAE`. The difference lies in what information the anchor carries: language anchors semantic nouns, whereas **physical actions anchor geometry, affordances, and causal dynamics**—out of which object categories emerge naturally as a consequence of how objects behave under interaction.

---

## Conclusion

**Static ImageNet accuracy measures view-invariant noun clustering—it does not demonstrate that a model can learn a good world representation space.** Evaluating encoders without geometry, topology, or physical dynamics systematically rewards objectives that discard the very spatial and causal structure required to act in the real world. Grounding representation learning in external physical interactions (`WAE`) removes collapse without distributional distortion, allowing compact geometry, high-accuracy scene recognition, physical affordances, and dynamical laws to emerge together.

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
