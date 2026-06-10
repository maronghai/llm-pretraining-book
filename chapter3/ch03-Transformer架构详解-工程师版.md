# 第3章 Transformer 架构详解（高级ML工程师版）

> 目标读者：高级ML工程师。聚焦架构维度选择、参数计数、工程实现关键点。

---

## 3.1 架构总览

```
输入序列 [x_1, x_2, ..., x_n]  (每个 x_i 是 token ID)
    │
    ▼
Token Embedding → Positional Encoding → Dropout
    │
    ▼                                            ═══ 重复 L 次 ═══
    ┌─────────────────────────────────────┐
    │  LayerNorm (Pre-LN)                 │
    │      ↓                              │
    │  Multi-Head Attention               │
    │      ↓                              │
    │  Residual + Dropout                │
    │      ↓                              │
    │  LayerNorm (Pre-LN)                 │
    │      ↓                              │
    │  Feed-Forward Network (SwiGLU)      │
    │      ↓                              │
    │  Residual + Dropout                │
    └─────────────────────────────────────┘
    │
    ▼
LayerNorm → LM Head (线性投影) → Softmax
    │
    ▼
词表概率分布 [p_1, p_2, ..., p_V]
```

## 3.2 嵌入层（Embedding）

**Token Embedding：** 将离散 token ID 映射为连续向量。

$$x_{\text{token}} = E[t] \in \mathbb{R}^d$$

其中 $E \in \mathbb{R}^{V \times d}$ 为可学习的 embedding 矩阵。

**参数对比（不同词表大小）：**

| 模型 | V | d | Embedding 参数 | 占比 |
|------|---|----|---------------|------|
| GPT-2 Small | 50,257 | 768 | 38.6M × 2 | 51% |
| GPT-2 XL | 50,257 | 1,600 | 80.4M × 2 | 19% |
| Llama 3 8B | 128,256 | 4,096 | 525M × 2 | 13% |
| Llama 3 405B | 128,256 | 16,384 | 2.1B × 2 | 1% |

**占比 $V/kd$ 随 $d$ 增大而减小**（大模型被 FFN/Attention主导）。

注意：许多现代 LLM（如 Llama 系列）**不 tie embedding**——输入和输出 embedding 是独立的矩阵。部分早期模型（如 GPT-2）共享输入和输出 embedding 矩阵（weight tying）。

## 3.3 缩放点积注意力

### 3.3.1 公式与实现

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

**为什么需要 $\sqrt{d_k}$？** 直观解释——若 $d_k=64$、$q$ 和 $k$ 的每个分量 ~ N(0,1)，点积 ~ N(0,64)。最大值 ~ $4\sqrt{64} = 32$。softmax 输入若为 [30, 31, 32, 0, ...]，结果几乎 one-hot（梯度消失）。除以 $\sqrt{64}=8$ 后分布更温和。

### 3.3.2 因果掩码

GPT 系列使用因果（自回归）注意力：
$$\text{Attention}_{\text{causal}}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$

其中 $M \in \mathbb{R}^{n \times n}$ 为上三角掩码矩阵：
$$M_{ij} = \begin{cases} 0 & i \ge j \\ -\infty & i < j \end{cases}$$

加 $-\infty$ 后 softmax 输出为 0，保证位置 $i$ 只能关注 $j \le i$。

**实现优化：** 不实际计算 $-\infty$，而是用 mask 后 softmax 前将上三角写为 $-1.0 \times 10^9$ 或使用 flash attention 的内核掩码。

### 3.3.3 Flash Attention 简介

标准注意力在 $n \times n$ 注意力矩阵上需要 $O(n^2)$ 显存。Flash Attention（Dao et al., 2022）通过**分块**和**重计算**将显存降至 $O(n)$。

核心思想——将 $Q, K, V$ 分块到 SRAM（~192KB）中计算，不写回 HBM（~80GB）：
- **前向：** 分块计算 $\text{softmax}$，用 online softmax 技巧合并各块结果
- **反向：** 不存 $n \times n$ 注意力矩阵，在反向传播时重计算

Flash Attention 2 进一步优化并行性，在 H100 GPU 上可达 ~120 TFLOPS（利用率约 60%）。

## 3.4 多头注意力参数设计

### 3.4.1 典型配置

| 模型 | d | h | d_k | MHA 参数 |
|------|---|----|-----|---------|
| GPT-2 Small | 768 | 12 | 64 | 2.36M |
| GPT-3 175B | 12,288 | 96 | 128 | 603M |
| Llama 3 8B | 4,096 | 32 | 128 | 67M |
| Llama 3 70B | 8,192 | 64 | 128 | 268M |
| Llama 3 405B | 16,384 | 128 | 128 | 1.07B |

### 3.4.2 GQA——为什么要用？

推理时，GPT 模型为每个请求缓存 KV 矩阵（KV cache）。对 batch size $b$、序列长度 $n$，KV cache 大小为：
$$\text{MHA: } 2 \times b \times n \times d \times \text{bytes\_per\_param}$$
$$\text{GQA (g groups): } 2 \times b \times n \times d \times (g/h) \times \text{bytes\_per\_param}$$

**具体数字：** Llama 3 405B + FP16 + batch=1 + 128K 上下文：
- MHA：$2 \times 1 \times 128K \times 16,384 \times 2 \text{ bytes} = 8 \text{ GB/请求}$
- GQA (8 组)：$8 \times (16/128) = 1 \text{ GB/请求}$

在部署时的 1000 请求并发下，MHA 需要 8TB KV cache，GQA 仅 1TB。

## 3.5 前馈网络

### 3.5.1 FFN 维度选择

原始 Transformer：$d_{\text{ff}} = 2048$ 对 $d = 512$（4×）。
Llama 系列维持 $\sim 8d/3$ 因 SwiGLU 增加了一个权重矩阵。

**SwiGLU 详解：**
$$\text{SwiGLU}(x) = (\text{SiLU}(xW_g)) \odot (xW_1) W_2$$
$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

SiLU 是平滑的、非单调激活函数。与 ReLU 相比，它在负值区域不截断到 0，保留更多信号。

### 3.5.2 FFN 占模型参数比例

GPT-3 175B 中：96 层 × 每层 4 个 weight 矩阵（2 个 FFN + 2 个 Attention 投影）中，FFN 占约 2/3 总参数。

**计算：** 每层 MHA 参数 $4d^2$，FFN 参数 $3 \times d \times (8d/3) = 8d^2$。FFN : MHA = 2 : 1。

## 3.6 层归一化（LayerNorm）

**Pre-LN 结构（现代标准）：**
```
x + Attention(LayerNorm(x))     # 子层 1
x + FFN(LayerNorm(x))            # 子层 2
```

**RMS Norm（Root Mean Square Layer Normalization）：**

Llama 等模型使用 RMS Norm 代替 LayerNorm，省去均值减法：

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

**计算量对比：** LayerNorm 需计算均值 $\mu$ 和方差 $\sigma^2$（$2d$ 次运算）；RMSNorm 仅需 RMS（$d$ 次运算）。

## 3.7 位置编码实现

### 3.7.1 学习式位置编码（BERT）

BERT 直接学习一个位置 embedding 矩阵 $P \in \mathbb{R}^{\text{max\_len} \times d}$。每一层的输入 $x_i$ 加上 $P[i]$。

问题：训练时最大长度为 512，推理时超过 512 的位置没有 embedding。

### 3.7.2 RoPE 实现（Llama 系列）

RoPE 在注意力计算前对 $Q$ 和 $K$ 进行旋转：

```python
def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [batch, heads, seq_len, dim]
    # cos, sin: [seq_len, dim]
    seq_len, dim = x.shape[-2], x.shape[-1]
    x_rotated = torch.cat([-x[..., dim//2:], x[..., :dim//2]], dim=-1)
    return x * cos + x_rotated * sin
```

**频率设置：** $\theta_i = \text{base}^{-2i/d}$。base 默认为 10000（原始 RoPE），Llama 3 用 500000 支持更长上下文。

base 越大，低频分量越多（旋转更慢），能编码更远的相对位置。

## 3.8 架构升级路径：GPT-2 → Llama 3

| 特性 | GPT-2 (2019) | GPT-3 (2020) | Llama 2 (2023) | Llama 3 (2024) |
|------|-------------|-------------|---------------|---------------|
| 激活函数 | GELU | GELU | SwiGLU | SwiGLU |
| FFN 结构 | 标准 4× | 标准 4× | SwiGLU 8d/3 | SwiGLU 8d/3 |
| Norm | LayerNorm | LayerNorm | RMSNorm | RMSNorm |
| Norm 位置 | Pre-LN | Pre-LN | Pre-LN | Pre-LN |
| PE | 学习式 | 学习式 | RoPE | RoPE (500K) |
| Attention | MHA | MHA | GQA | GQA |
| 词表大小 | 50,257 | 50,257 | 32,000 | 128,256 |
| 上下文 | 1,024 | 2,048 | 4,096 | 8K-128K |

---

## 本章引用

1. Vaswani, A. et al. "Attention Is All You Need." NeurIPS, 2017.
2. Touvron, H. et al. "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv, 2023.
3. Dubey, A. et al. "The Llama 3 Herd of Models." arXiv, 2024.
4. Su, J. et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding." 2021.
5. Dao, T. et al. "Flash Attention: Fast and Memory-Efficient Exact Attention." NeurIPS, 2022.
6. Ainslie, J. et al. "GQA: Training Generalized Multi-Query Transformer Models." 2023.
