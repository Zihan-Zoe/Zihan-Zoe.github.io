**Author:** Zihan Jin  
**Benchmark code and project page:** [PhysWall-Bench](https://github.com/Zihan-Zoe/PhysWall-Bench) · [Project Page](https://zihan-zoe.github.io/PhysWall-Bench/)  
**Related paper:** [*VAJP: A Masked Video–Action JEPA for Millisecond Control and Physical Adaptation*](https://arxiv.org/abs/2612.29977) (arXiv:2612.29977)

---

## The short version

**Frontier models can already think through physics slowly, but the real world does not wait for them to finish.** Pause time and hand it exact physical state, and OpenAI Skydive solves cart-pole swing-up, balancing through a camera blackout, and braking on ice. Let time run normally, and it scores 0% on every dynamic task. What crosses this wall is not a larger model, but a small local world model that can play the next few steps forward in its head.

## What OpenAI Skydive does well

OpenAI `Skydive` is a streaming desktop agent: it watches live screen video and drives the mouse and keyboard directly, with no task-specific training. On quasi-static tasks it behaves much like a person who knows how to use a computer:

- **It handles quasi-static navigation.** On `T0` TwoRoom (move a dot through a doorway to a goal) it succeeds 75% of the time (6/8), the fastest run taking 1.5 s and two clicks.
- **With time paused, its physical reasoning is correct.** We made the physics turn-based (paused after every move) and supplied exact state. Skydive and `gpt-6.2-sol` then solve cart-pole swing-up, balancing through a 300 ms blackout, and icy braking, all at 100%. The 8B `Qwen3-VL-8B` stays at 0%.
- **It finds its own strategies.** Given only pixels, Skydive opened a dropdown in the interface by itself and switched on exact physics numbers. On swing-up it invented **action chunking** on its own: bursts of 4, 8, and 10 clicks to pump energy into the pole, then single clicks for fine stabilization. After a failure it recognizes the red Reset button and clicks it to try again.

So the problem is not that it does not understand physics. It understands the interface, the goal, and the physical rules at the declarative level. The problem is elsewhere.

## Where it breaks: four walls

Five tasks take the problem apart, each changing one factor:

| Task | What it tests | Wall |
| :--- | :--- | :--- |
| `T0` TwoRoom | Quasi-static navigation (calibration) | none |
| `T1a` / `T1b` Pendulum / CartPole swing-up | Unstable dynamics | **Control bandwidth** |
| `T2` Blind CartPole | Camera blackout of 100–400 ms after an impulse | **Occlusion** |
| `T3` Ice Cliff | Nearly frictionless; one touch of the cliff ends the episode | **Momentum** |
| Turn-based control | Pixels only vs. exact numbers | **Pixel-to-velocity grounding** |

![The five PhysWall-Bench tasks, with the exact-state Oracle (left) and the local world model VAJP (right) on identical seeds](assets/physwall_task_gallery.png)

**1. Bandwidth.** Skydive's measured median interval between commands is 1,544 ms, about 0.65 Hz. The unstable dynamics of an inverted pendulum cap the tolerable control delay at roughly 75 ms. To show this is not a matter of intelligence, we add delay to an **Oracle that reads exact simulator state and runs an analytic optimal controller**: 100% up to 40 ms, 2% at 80 ms, and 0% at 100 ms and beyond. Perfect perception plus perfect knowledge still fails once the delay is high.

**2. Occlusion.** In `T2` we set latency to **0 ms** and only black out the camera briefly. A purely reactive controller can only hold its last action while it cannot see, and at blackouts of 200 ms or more it scores 0%. What is missing is not speed but the ability to keep propagating momentum internally while blind.

**3. Momentum.** On ice, speed once gained cannot be shed in time. In `T3`, a reactive controller at 0 ms crashes into the cliff 100% of the time. MPC with lookahead reaches 100% at 0 ms, but with 200 ms of delay it crashes 100% of the time again. Braking before an irreversible boundary requires multi-step lookahead, and that lookahead has to be fast.

**4. Pixel-to-velocity grounding.** Back in turn-based mode, remove only the exact numbers and keep the pixels: Skydive falls from 100% to 0% on `R1b` and to 33% on `R2`, and `gpt-6.2-sol` falls to 0% on `R2`. Even with time paused, reading velocity off pixels goes wrong.

Even when paused, `gpt-6.2-sol` thinks for 1.6–2.7 s per step of 0.06–0.10 s of physical time, 25–35× slower than real time. **Humans do not pass either**: across 12 live episodes, people score 100% on `T0` and fail every `T1`–`T3` trial (0/11). On the ice cliff, one person learned to brake early within a single session, surviving 2.54 s instead of 0.36 s, but still did not reach the goal.

## What a physical world model brings

Our reference is VAJP ([Jin et al., 2026](https://arxiv.org/abs/2612.29977)), a 1.9M-parameter local pixel world model: raw RGB in, frozen DINOv2 features, about 2 minutes of training per task on 180–220 demonstrations, and 3.6 ms per forward pass of the model core.

| Task | Exact-state Oracle | Real-time OpenAI Skydive | VAJP |
| :--- | :---: | :---: | :---: |
| `T1a` Pendulum (200 ms) | 8% | 0% | **30%** |
| `T1b` CartPole (≥100 ms) | 0% | 0% | **42%** |
| `T2` Blind (200/300/400 ms) | 0% | 0% | **98% / 84% / 88%** |
| `T3` Ice Cliff | 0% (100% crash) | 0% | **100% (0% crash)** |

![Latency, blackout, and ice-cliff sweeps (50 fixed seeds per task), overlaid with live OpenAI Skydive and human trials](assets/physwall_hero.png)

Three things make it work:

- **It is fast.** Pixels to action take about 11.5 ms end to end, so it runs inside the control loop rather than outside it.
- **It keeps predicting while blind.** On `T2` we run a strict control: the same 1.9M architecture, the same frozen features, and the same demonstrations, with only forward prediction removed (`Pure-BC`). Success drops from 84–98% to 30–38%. Surviving the blackout comes from internally propagating momentum, not from having seen 200 demonstrations.
- **It rehearses before acting.** On `T3`, VAJP spends 2 ms preplaying the next few steps in latent space, starts braking before the cliff, and arrives safely 100% of the time.

![T2 Blind CartPole at 0 ms latency with a 300 ms blackout: exact-state Oracle (left) vs. VAJP (right)](assets/physwall_t2_blind_cartpole.gif)

## The two are complementary

The large model decides *what* to do: it reads the interface, the goal, and the rules, and even invents strategies. The small world model handles *how*: within a loop of tens of milliseconds it deals with momentum, occlusion, and irreversible boundaries. This matches the trend discussed in VAJP: for a streaming agent to survive real physics, it needs a faster layer running beneath it.

## Limitations

- VAJP is trained per task from demonstrations, while OpenAI Skydive is zero-shot. This is not a contest between them; VAJP serves as evidence that a small local world model can cross these walls. The fairness argument rests on the exact-state Oracle, whose setting is itself biased in favor of streaming agents (details on the [project page](https://zihan-zoe.github.io/PhysWall-Bench/report.html)).
- The live Skydive and human trials have only 2–8 episodes per task: enough as reality anchors, but not large-sample statistics.
- VAJP itself reaches only 30–42% on `T1a` / `T1b`; real-time swing-up of unstable systems is far from solved.

## Closing

Physical reasoning and physical control are two different things. The first can take its time; the second has to finish before the world changes. Frontier models already have the first. The second needs a world model that is fast, looks ahead, and keeps predicting when it cannot see.

---

## Citation

If this post or PhysWall-Bench is useful to you, please cite:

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
