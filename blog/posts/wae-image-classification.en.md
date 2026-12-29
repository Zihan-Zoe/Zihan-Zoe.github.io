**Author:** Zihan Jin  
**Preprint:** [*World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels*](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning) (alphaXiv, 2026)

---

## The short version

**A high ImageNet score does not mean a model has learned a good representation of the world.** We tested five families of models and found that the methods with the highest classification scores tend to forget *where things are and how they move*. A small model with a low classification score does best on spatial position, robot interaction, and hidden physical laws.

## Why ask this question

For years, the standard way to judge a visual encoder has been to freeze it, train a linear classifier on ImageNet, and report the accuracy. Higher accuracy is taken to mean a better representation.

But every ImageNet image is an isolated photo: there is no time, no action, and no answer to "what happens if I push it?" To classify such photos well, a training objective learns to *ignore* where an object sits in the frame, how large it is, and from which angle it is seen, and to keep only *what it is*. That is fine for classification. For an agent that has to act, such as a robot or a navigating system, the discarded information is exactly what it needs.

## Our model: WAE

`WAE` (World-Anchored Encoder) is trained not with class labels but with **actions**: it sees a sequence of observations and the actions taken, and predicts whichever observations or actions are hidden. The actions come from outside and the model cannot change them, so the representation cannot take the shortcut of collapsing to a constant. As a result, WAE needs no distributional regularizer such as `SIGReg` and no EMA teacher.

ImageNet has no real actions, so we use **virtual camera motion** as the action: how far the crop window shifts and how much it zooms. Every `WAE` in this post is a small model trained from scratch: an 11.2M-parameter ResNet-18 on ImageNet-100 (5 minutes on one GPU), and a 1.08M-parameter model on the robot and physics data (about 1 minute on one GPU).

---

## Experiment 1: classification and spatial information move in opposite directions

On ImageNet-100 (100 classes, 50,000 training images) we measure two things, with every encoder frozen:

- **Classification accuracy**: the usual linear probe.
- **Relative-position R²**: take two crops of the same image and ask how far the second is shifted and zoomed relative to the first. A higher R² means the representation keeps more spatial information; near zero means it has lost it.

| Model | Training data | Classification | Relative-position R² |
| :--- | :--- | :---: | :---: |
| DINOv2-Small | 142M images | **90.0%** | +0.117 |
| CLIP ViT-B/32 | 400M image–text pairs | 85.0% | +0.048 |
| Supervised ResNet-18 | ImageNet-100 | 54.0% | −0.001 |
| LeJEPA | ImageNet-100 | 30.6% | −0.066 |
| **WAE (ours)** | ImageNet-100 | 25.6% | **+0.226** |

The two columns rank the models almost in reverse. Supervised training and LeJEPA raise classification accuracy while spatial information drops to zero or below. DINOv2 and CLIP, trained on hundreds of millions of images, keep only a little of it. WAE has the lowest classification score but retains about 2× the spatial information of DINOv2 and about 4.7× that of CLIP.

![Static classification compared with spatial geometry, robot interaction, and hidden physical laws](assets/fig_imagenet_counterexample.png)

## Experiment 2: tasks that require acting

Next we move to two tests closer to the physical world:

- **LIBERO-Spatial**: 500 real videos of a robot arm working in a kitchen. From a single frame, tell which **interaction phase** the arm is in (approach / grasp / carry / place).
- **PhysClass**: four objects that **look identical** but are light, heavy, attached to a spring, or immovable. They can only be told apart by how they move when pushed (chance is 25%). For fairness, we also feed the applied force directly to the other models' classifiers.

| Model | Parameters | Interaction phase | Hidden physics |
| :--- | :---: | :---: | :---: |
| DINOv2-Small | 22M | 85.9% | 41.9% |
| CLIP ViT-B/32 | 88M | 83.0% | 43.1% |
| Supervised ResNet-18 | 11.2M | 83.7% | 45.5% |
| LeJEPA | 11.2M | 80.4% | 42.8% |
| LeWM (official code) | 1.26M | 64.9% | 40.0% |
| **WAE (ours)** | 1.08M | **88.7%** | **81.5%** |

On a static task such as recognizing the scene, DINOv2, CLIP, the supervised model, LeJEPA, and WAE all land between 89% and 92%. But when objects look the same and differ only in their physics, the other models stay at 40–46% even with the force given to them, while WAE reaches 81.5%.

---

## What makes WAE learn this?

To rule out differences in architecture, we trained 7 versions on **the same 0.87M-parameter encoder**, changing one thing at a time:

| Version | What changed | Interaction phase | Hidden physics |
| :--- | :--- | :---: | :---: |
| **WAE** | — | **88.7%** | **81.5%** |
| WAE + SIGReg | add a distributional regularizer | 88.0% | 39.0% |
| Vision only | remove the actions | 67.7% | 42.2% |
| Shuffled actions | actions no longer match the video | 67.6% | 30.1% |
| Pixel autoencoder | reconstruct pixels instead | 75.5% | 46.0% |
| LeWM (official) | forward prediction only + SIGReg | 64.9% | 40.0% |
| Random encoder | no training | 65.8% | 43.5% |

![Controlled 7-model causal ablation on LIBERO-Spatial and PhysClass (including official LeWM)](assets/fig_emergent_visual_classification.png)

What this shows:

1. **The actions have to be real.** Removing or shuffling them costs about 21 points on interaction phase, and hidden physics falls to 30–42%, below an untrained random encoder (43.5%). What the model learns comes from the correspondence between actions and frames.
2. **The distributional regularizer hurts.** Adding `SIGReg` alone drops hidden physics from 81.5% to 39.0%. The regularizer spreads the representation out to fill a Gaussian ball (effective rank rises from 16.7 to 49.2), filling it with background information unrelated to physics.
3. **Reconstructing pixels is not understanding physics.** The pixel autoencoder recognizes scenes and shapes well, but it memorizes the image itself and fails on hidden physics.
4. **Forward prediction alone is not enough.** LeWM only learns "given the action, predict the next frame." The next frame usually looks much like the current one, so the model can lower its error without paying much attention to the action, and it ends up insensitive to actions.

### A probe also misses a "folded" map

In the TwoRoom navigation environment from our paper (two rooms separated by a wall), a model trained with `SIGReg` still reads out position with a linear-probe R² of 0.911, so its representation looks fine. In fact it places points on opposite sides of the wall next to each other (the cross-wall folding rate rises from 0.07% to 10.1%), and planning with it succeeds 27.3% of the time instead of 89.3%. The probe score alone gives no sign of the problem.

---

## Another view: every method looks for an external anchor

If an encoder only predicts its own outputs, the easiest solution is to map every image to the same point (collapse). The ways different methods avoid collapse can be read as choosing different external anchors:

| Method | External anchor | Needs extra anti-collapse? | What it learns | What it misses |
| :--- | :--- | :---: | :--- | :--- |
| LeJEPA / DINO | none (crops of one image) | yes (SIGReg / EMA) | object categories | position, dynamics |
| SimCLR | image identity | yes (negatives) | telling images apart | a continuous spatial metric |
| CLIP | text captions | no | strong semantic categories | text rarely describes motion or force |
| **WAE** | physical actions | no | space, interaction, hidden physics | needs data with actions |

Seen this way, CLIP is a *language-anchored encoder*: the text lies outside the visual encoder and the model cannot change it, so CLIP also needs no extra anti-collapse machinery. The difference is what the anchor carries. Text tells the model *what something is*; actions tell it *where it is, how it moves, and what happens when it is pushed*.

---

## Limitations

- WAE's ImageNet classification score is clearly lower than the other models' (25.6%). The claim of this post is not that WAE classifies better, but that classification accuracy does not measure representation quality.
- When regressing the pixel coordinates of the robot's end effector on LIBERO, DINOv2 with 224×224 inputs (R² 0.963) is more precise than WAE with 64×64 inputs (0.825).
- WAE needs data with actions; for collections of static photos it offers no advantage.

## Closing

ImageNet classification measures whether a model can recognize *what* something is, not whether it understands *where* things are and *how* they move. Choosing representations by classification score alone systematically favors methods that throw away spatial and physical information. Anchoring representation learning to real actions lets a very small model learn spatial position, interaction state, and hidden physical laws together.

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
