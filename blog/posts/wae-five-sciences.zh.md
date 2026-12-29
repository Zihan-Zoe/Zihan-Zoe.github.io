**作者：** Zihan Jin  
**论文：** [*World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels*](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning)（alphaXiv，2026）  
**项目页：** [World-Anchored Encoders](https://zihan-zoe.github.io/World-Anchored-Encoders/)（代码即将发布）

---

## 一句话版本

**很多科学实验和机器人一样，都有一个"从外部施加、模型改不了"的量。** 机器人有动作，细胞有基因扰动，神经元有刺激，大气有太阳辐射，流体有外力。World-Anchored Encoders（WAE）用这个量锚定编码器，不需要 `SIGReg`、EMA 教师或像素解码器，就能避免表征塌缩。同一套做法，在五个学科的真实数据上都能单卡几分钟训完，并且与各领域的官方基线正面对比。

## 从机器人到科学：其实是同一个问题

不同学科的实验系统，大多可以写成同一个因果结构：

$$x_{t+1} = F(x_t, a_t;\ \varphi), \qquad u_t = g(x_t, \varepsilon_t)$$

隐藏的物理状态 $x_t$ 在外部干预 $a_t$ 的驱动下演化，$\varphi$ 是未知参数（质量、粘性……），而我们只能看到带噪声的测量 $u_t$。

JEPA 类世界模型想在隐空间里学 $F$，绕不开塌缩问题：编码器把所有观测都映射成同一个点，预测误差就是零。常见的解法是 `SIGReg` 这类分布正则，它要求隐空间接近各向同性高斯。但真实的物理状态空间往往是低维、非凸的，比如有墙的房间、单摆的相图、海马体里的线性跑道。强行把它撑成高斯球，会扭曲结构（TwoRoom 上的例子见[这一篇](post.html?slug=sigreg-tworoom-folding&lang=zh)）。

WAE 换了一个思路：**不规定隐空间的形状，而是让它必须能解释外部干预。** 干预是实验者施加、仪器记录下来的，编码器没法把它变成常数，所以塌缩的解自然就不成立了。

| 学科 | 观测 $u_t$ | 外部锚点 $a_t$ |
| :--- | :--- | :--- |
| 经典力学 | 原始 RGB 视频 | 施加的力 / 控制动作 |
| 虚拟细胞 | Perturb-seq 单细胞表达 | 被扰动基因的 ESM2 蛋白嵌入 |
| 神经科学 | 电生理 spikes、双光子钙信号 | 行为运动学、视觉刺激 |
| 全球气象 | ERA5 再分析场 | 大气层顶太阳辐射、地形 |
| 二维湍流 | Navier–Stokes 涡量场 | 体积外力场 |

## 一个模型，四种科学问题

WAE 把观测隐变量和干预排成一条交替序列 $[z_0, a_0, z_1, a_1, \dots]$，用一个双向 Transformer 去补全被遮住的位置。遮住哪里，就回答哪种问题：

1. **前向 / 反事实：** 遮住未来的状态。"如果施加这个扰动，会发生什么？"
2. **回溯：** 遮住过去的状态。"在此之前系统是什么样？"
3. **填补：** 遮住中间的状态和干预，用来修补缺失的测量，在机器人上就是一步规划。
4. **逆向发现：** 遮住所有干预。"是什么干预造成了这些变化？"

第 4 种在科学里尤其有价值：从表达谱反推是哪个基因被扰动了，或者从涡量场反推未知的外力。

训练分两步：先用**干预优先**的热启动，让编码器先学会解释干预、辨识隐藏参数；再放开**双向联合掩码**，一起学这四种问题。

## 五个学科里看到了什么

### 1. 经典力学：从像素里长出相图和牛顿定律

![原始像素单摆与 Duffing 振子：SIGReg 把二维相图打散到 32–46 个维度，WAE 恢复出清晰的二维相图](assets/wae_phase_space.png)

- **相图：** 在单摆和 Duffing 振子的原始视频上，WAE 前两个主成分就占了 90% 以上的方差，用 SINDy 拟合方程的 R² 是 0.79 / 0.88；`SIGReg` 只有 0.10–0.34。
- **F = ma：** 在"质量看不见"的推物体任务上，固定历史、只扫描反事实的力，WAE 预测的加速度对力呈线性，斜率接近 $1/m$，在没见过的质量上也成立（ID R² 0.915）。
- **因果性：** 直接沿隐空间里的 $1/m$ 方向做干预，响应的选择性是其他方向的 6.8 倍。

### 2. 虚拟细胞：76 秒训练，还能反推基因

在 Norman 2019 Perturb-seq 数据（11 万个 K562 细胞）上，WAE 以冻结的 ESM2 蛋白嵌入作为基因锚点：

- 单卡训练 76 秒，比官方 GEARS 快 37 倍。
- 在 DE20 Δr 上比 GEARS 高 0.141，也优于 CPA 和 Arc STATE。In-Context 版本的 MSE 是 0.0957，在所有方法中最低。
- 在最难的"两个基因都没见过"的组合上，误差约为 GEARS 的一半。
- **逆向发现：** 只看表达变化，在 233 个候选基因里找出被扰动的靶点，Recall@10 达到 54.6%。这是前向模型做不到的。

![Perturb-seq：未见扰动的转录 PCA、最难组合 ETS2+PRTG 上的 Top-20 差异基因、16 个组合的基因程序热图](assets/wae_virtual_cell.png)

### 3. 神经科学：理想的神经流形，外加双向动力学

- 大鼠海马 CA1 跑线性跑道时，理想的神经流形是一条"位置单调、左右分开"的双支轨迹。WAE 恢复出了这个结构，解码 R² 在 4 只大鼠上平均为 0.761，官方 CEBRA-Behavior 是 0.718。
- 在猕猴 Area 2 伸手任务上，位置 R² 比 CEBRA 高 0.300。在 Allen V1 双光子钙成像上，也超过了 CEBRA。
- 同一个模型还能做神经活动的前向预测（R² 0.729）、回溯（0.738）和伪影填补（0.815）。

![上：大鼠 CA1 留出数据上的三维海马流形，WAE（R² 0.93）把向右（暖色）和向左（冷色）的跑动清晰分成两支，优于原始 PCA（0.59）和官方 CEBRA-Behavior（0.83）。下：猕猴 Area 2 上的前向预测、过去回溯和缺口填补](assets/wae_neuroscience.png)

### 4. 全球气象：太阳是最好的锚点

太阳辐射可以按天文公式精确算出来，是一个完美的外部干预。

- 在 ERA5（5.625°）上，WAE 的全球 2 米气温在每个预报时效上都优于官方 ClimaX 和 ClimODE，RMSE 低 15–22%。
- **回溯：** 往回推 24 小时，结果稳定，误差是 403.5；把 ClimODE 反向积分，误差会发散到 6×10⁵。
- **反事实：** 保持初始大气不变，把太阳"昼夜对调"12 小时。被照亮的大陆升温约 5K，变暗的大陆降温，海洋几乎不动，模型自己学出了海陆热惯性的差别。

![ERA5：+24h 全球 2 米气温预报、−24h z500 回溯、12h 昼夜太阳对调的反事实](assets/wae_weather.png)

### 5. 二维湍流：一个双向模型，打平两个 FNO

- 同一个 WAE 同时做前向和回溯，和两个分别训练的官方 FNO 打平（前向 0.198 对 0.197，回溯 0.225 对 0.224），比 U-Net 误差低 33%。
- **逆向发现：** 一次前向反推未知的 Kolmogorov 外力场，R² 达到 0.994。把它送回精确的 RK4 谱求解器重放，结果吻合。
- 随着隐藏粘性 ν 变大，前向和回溯的难度差距单调拉开到 40%，相当于从数据里量出了热力学的"时间之箭"。

![2D Navier–Stokes：双向回溯与前向推演、一次反推的外力场、RK4 求解器重放、随粘性变化的时间之箭](assets/wae_fluid.png)

## 迈向统一：一个模型学五个学科

既然五个学科都能写成同一套 $(z_t, a_t)$ 语法，能不能只用一个模型？**Omni-WAE** 的共享核心有 15.8M 参数，不加任何领域编号，同时学五个领域：

- 总参数比五个独立模型小 3.7 倍。
- 在虚拟细胞和含噪神经动力学上出现了正迁移。
- 不同领域在内部共享的子空间，重叠程度是随机基线的 4.6–5.0 倍。
- 把核心 100% 冻结、留出一个领域只训小头，在没见过的逆向问题上最多提升 9.6 倍。

![Omni-WAE：单一核心与五个独立模型的对比、冻结核心的留一领域迁移、精确微分定律上的边界、跨领域共享子空间](assets/wae_omni.png)

## 局限

- **需要可测的外部干预。** 如果一个系统只能被动观测、没有记录下来的驱动量，WAE 的锚点就不存在。
- **冻结核心有边界。** 在需要精确微分定律的任务上，冻结的 Omni-WAE 核心迁移效果有限（见上图 c）。
- **流体上是打平，不是超越。** 优势在于一个模型同时做前向、回溯和逆向。
- **气象分辨率较低**（5.625°），离业务预报还很远。
- **代码尚未发布**，本文的数字来自项目页的预览版本。

## 结语

防止塌缩，不一定要给隐空间规定形状。只要系统里有一个从外部施加、被如实记录的干预，就可以用它来锚定表征，让隐空间长成系统本来的样子。机器人如此，细胞、神经元、大气和流体也是如此。

WAE 在图像表征上的表现（为什么 ImageNet 分数高不代表世界表征好），见[另一篇 blog](post.html?slug=wae-image-classification&lang=zh)。

---

## 引用

```bibtex
@misc{2612.world-anchored-physical-representation-learning,
  title={World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels},
  author={Zihan Jin},
  year={2026},
  publisher={alphaXiv},
  url={https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning},
}
```

相关的视频–动作联合预测骨干：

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
