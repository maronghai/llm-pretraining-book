# 第3章 Transformer 架构详解（研究生/研究员版）

> 目标读者：研究生、AI研究员。包含完整公式推导、雅可比分析、梯度流性质。

---

## 3.1 总体架构

Transformer（Vaswani et al., 2017）由 $L$ 个相同层的堆叠组成，每层包含两个子层：

1. **多头注意力（Multi-Head Attention, MHA）**
2. **前馈网络（Feed-Forward Network, FFN）**

每个子层外包裹残差连接和层归一化：
$$\boldsymbol{x}^{(\ell+1)} = \text{LayerNorm}\left(\boldsymbol{x}^{(\ell)} + \text{Sublayer}(\boldsymbol{x}^{(\ell)})\right)$$

或采用 Pre-LayerNorm（后文讨论，GPT/BERT 变体）：
$$\boldsymbol{x}^{(\ell+1)} = \boldsymbol{x}^{(\ell)} + \text{Sublayer}\left(\text{LayerNorm}(\boldsymbol{x}^{(\ell)})\right)$$

**符号约定：**
- $n$：序列长度
- $d$：模型隐藏维度（$d_{\text{model}}$）
- $h$：注意力头数
- $d_k = d/h$：每个注意力头的维度
- $L$：层数
- $V$：词表大小

## 3.2 缩放点积注意力（Scaled Dot-Product Attention）

### 3.2.1 定义

**定义 3.1（注意力函数）** 给定查询矩阵 $Q \in \mathbb{R}^{n \times d_k}$、键矩阵 $K \in \mathbb{R}^{n \times d_k}$、值矩阵 $V \in \mathbb{R}^{n \times d_v}$：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V \in \mathbb{R}^{n \times d_v}$$

其中 softmax 按行（最后两个维度）施加。

**缩放因子 $1/\sqrt{d_k}$ 的原因：**

设 $q, k \in \mathbb{R}^{d_k}$ 为独立随机变量，各分量 $q_i, k_i \sim \mathcal{N}(0, 1)$，且相互独立。则点积的均值和方差：
$$\mathbb{E}[q^\top k] = \sum_{i=1}^{d_k} \mathbb{E}[q_i k_i] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$$

$$\text{Var}(q^\top k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = \sum_{i=1}^{d_k} \left(\mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - \mathbb{E}[q_i]^2\mathbb{E}[k_i]^2\right) = d_k$$

因为 $q_i, k_i \sim \mathcal{N}(0,1)$，$\mathbb{E}[q_i^2] = \text{Var}(q_i) + (\mathbb{E}[q_i])^2 = 1$。

若 $d_k$ 较大，$q^\top k$ 的方差 $d_k$ 会导致 softmax 的输入集中在极值区域。除以 $\sqrt{d_k}$ 后，方差归一化为 1：
$$\text{Var}\left(\frac{q^\top k}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1$$

**经验证实：** 无缩放时，softmax 梯度在 $d_k$ 较大时趋于消失（softmax 接近 one-hot，梯度接近 0）。

### 3.2.2 注意力计算的矩阵形式及复杂度

$$\text{Attention}(Q, K, V) = \underbrace{\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)}_{A \in \mathbb{R}^{n \times n}} V$$

**计算复杂度分析：**
1. $QK^\top$：$O(n^2 d_k)$
2. Softmax（逐行）：$O(n^2)$
3. $A \cdot V$：$O(n^2 d_v)$

总复杂度：$O(n^2 d_k + n^2 d_v)$。当 $d_k = d_v = O(d)$ 时，为 $O(n^2 d)$。序列长度 $n$ 是主导项——这是 Transformer 的长序列瓶颈。

### 3.2.3 注意力分数的 Jacobian

设 $S = QK^\top/\sqrt{d_k} \in \mathbb{R}^{n \times n}$，$A = \text{softmax}(S)$（行式 softmax），$O = AV \in \mathbb{R}^{n \times d_v}$。

**命题 3.1（注意力对 Q 的梯度）**
$$\frac{\partial \mathcal{L}}{\partial Q} = \frac{1}{\sqrt{d_k}} (\nabla_S \mathcal{L}) K$$

其中 $\nabla_S \mathcal{L} \in \mathbb{R}^{n \times n}$，且对每行 $i$：
$$(\nabla_S \mathcal{L})_{i,:} = A_{i,:} \odot \left((\nabla_O \mathcal{L}) V^\top - \mathbb{1}_n A_{i,:}^\top (\nabla_O \mathcal{L}) V^\top\right)$$

其中 $\odot$ 为逐元素乘法，$\mathbb{1}_n$ 为全 1 列向量。

**证明（草图）：** 对行式 softmax $a = \text{softmax}(s)$，有 $\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)$。结合 $\frac{\partial \mathcal{L}}{\partial s_i} = \sum_j \frac{\partial \mathcal{L}}{\partial a_j} \frac{\partial a_j}{\partial s_i}$，可得上述结果。

此 Jacobian 的"竞争"结构（$\delta_{ij} - a_j$ 项）是注意力学习的核心：当两个位置高度关联时（$a_{ij}$ 大），梯度信号强；当无关联时，梯度被抑制。

## 3.3 多头注意力（Multi-Head Attention）

### 3.3.1 定义

**定义 3.2（Multi-Head Attention）**

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

其中：
$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

投影矩阵：
- $W_i^Q \in \mathbb{R}^{d \times d_k}$
- $W_i^K \in \mathbb{R}^{d \times d_k}$
- $W_i^V \in \mathbb{R}^{d \times d_v}$
- $W^O \in \mathbb{R}^{h d_v \times d}$

通常 $d_k = d_v = d/h$。

### 3.3.2 参数计数

每个头的参数：
- $W_i^Q$：$d \times d_k = d \times d/h = d^2/h$
- $W_i^K$：$d \times d_k = d^2/h$
- $W_i^V$：$d \times d_v = d^2/h$

$h$ 个头投影总计：$3hd^2/h = 3d^2$

输出投影 $W^O$：$hd_v \times d = h(d/h) \times d = d^2$

**MHA 总参数：$4d^2$**

相比之下，单头 $d$ 维注意力的投影参数：$3d^2 + d^2 = 4d^2$。参数量相同！

**优势不在参数多，而在表示能力分拆：** $h$ 个头各有独立投影，使模型能在不同表示子空间关注不同的关系。

### 3.3.3 GQA 与 MQA（多查询/分组查询注意力）

原始 MHA 的 KV 头数与 Q 头数相同（都是 $h$）。为减少推理时 KV 缓存的大小，引入变体：

**MQA（Multi-Query Attention, Shazeer, 2019）：** 所有 Q 头共享同一个 $K,V$ 投影。KV 投影参数：$d^2$（而非 $hd^2/h = d^2$——注意 $hd^2/h$ 约简后同为 $d^2$，但 KV 缓存大小从 $O(h d_k n) = O(d n)$ 降至 $O(d_k n) = O(d/h \cdot n)$）。

**GQA（Grouped Query Attention, Ainslie et al., 2023）：** 将 Q 头分成 $g$ 组，每组共享一个 KV 头。当 $g=1$ 时退化为 MQA，$g=h$ 时为 MHA。

**Llama 3 405B 配置：** $h=128$ 个 Q 头，$g=8$ 组，16 个 KV 头。KV 缓存仅为 MHA 的 $16/128 = 12.5\%$。

## 3.4 前馈网络（FFN）

### 3.4.1 经典 FFN 与激活函数

原始Transformer：
$$\text{FFN}(x) = \text{ReLU}(x W_1 + b_1) W_2 + b_2$$

其中 $W_1 \in \mathbb{R}^{d \times d_{\text{ff}}}$，$W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$，通常 $d_{\text{ff}} = 4d$。

**参数计数：** $d \times 4d + 4d \times d = 8d^2$（约 MHA 的 2 倍）。

### 3.4.2 SwiGLU 变体（现代 LLM 标准）

Llama 系列、PaLM 等使用 SwiGLU：
$$\text{SwiGLU}(x) = (\text{SiLU}(x W_g)) \odot (x W_1) \, W_2$$

其中 $\text{SiLU}(x) = x \odot \sigma(x)$，$\sigma$ 为 sigmoid 函数。

**参数调整：** SwiGLU 有三个权重矩阵，为保持参数数相近，$d_{\text{ff}}$ 通常设为 $8d/3$ 而非 $4d$。

### 3.4.3 FFN 的梯度行为

**命题 3.2（ReLU FFN 的梯度稀疏性）** 对 ReLU FFN，反向传播梯度 $\nabla_{W_1} \mathcal{L} = x^\top \odot \mathbb{1}\{x W_1 + b_1 > 0\} \cdot (\nabla_y \mathcal{L} W_2^\top)$。

其中 $\mathbb{1}\{\cdot > 0\}$ 导致约 50% 的梯度为 0（"dead ReLU"），这是 ReLU 的固有问题，SwiGLU 的平滑梯度可缓解。

## 3.5 层归一化（Layer Normalization）

### 3.5.1 定义

**定义 3.3（LayerNorm）** 对输入 $x \in \mathbb{R}^d$：
$$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$

其中：
$$\mu = \frac{1}{d}\sum_{i=1}^d x_i, \quad \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2$$

$\gamma, \beta \in \mathbb{R}^d$ 为可学习的缩放和偏移参数。

### 3.5.2 LayerNorm 梯度

**命题 3.3（LayerNorm 梯度）** 设 $y = \text{LayerNorm}(x)$，$\bar{y} = \partial \mathcal{L}/\partial y$ 为上游梯度，则：
$$\bar{x} = \frac{1}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma \odot \left(\bar{y} - \frac{1}{d}(\mathbb{1}^\top \bar{y}) \mathbb{1} - \frac{y \odot \bar{y}}{d} y\right)$$

**推导：** 记 $z = (x - \mu)/(\sqrt{\sigma^2 + \epsilon})$，$y = z \odot \gamma + \beta$。

首先，$\bar{z} = \bar{y} \odot \gamma$，$\bar{\gamma} = \bar{y} \odot z$，$\bar{\beta} = \bar{y}$。

关键在于从 $\bar{z}$ 到 $\bar{x}$ 的转换：
$$z = \frac{x - \mu}{\sigma_n} \quad \text{其中} \quad \sigma_n = \sqrt{\sigma^2 + \epsilon}$$

对 $x_i$ 求偏导时需考虑 $z$ 的每项对 $x_i$ 的依赖（通过 $\mu$ 和 $\sigma_n$）：
$$\frac{\partial \mathcal{L}}{\partial x_i} = \sum_j \frac{\partial \mathcal{L}}{\partial z_j} \frac{\partial z_j}{\partial x_i}$$

其中：
$$\frac{\partial z_j}{\partial x_i} = \frac{\delta_{ij}}{\sigma_n} - \frac{1}{d\sigma_n} - \frac{(x_j - \mu)(x_i - \mu)}{d \sigma_n^3}$$

代入整理即得上述紧凑形式。

### 3.5.3 Pre-LN vs Post-LN

**Post-LN（原始 Transformer）：** $\text{LayerNorm}(x + \text{Sublayer}(x))$
- 梯度需经过 LayerNorm 反向传播到残差分支，早期训练不稳定

**Pre-LN（GPT/BERT 现代变体）：** $x + \text{Sublayer}(\text{LayerNorm}(x))$
- LayerNorm 在子层之前，梯度可以直接流过残差路径，训练更稳定
- 成为 GPT-2/GPT-3/Llama/BERT 等模型的标准

## 3.6 残差连接与梯度流

### 3.6.1 梯度高速公路

**定理 3.1（残差连接保持梯度幅度）** 设 $F(x)$ 为任意子层函数，考虑：
$$x^{(\ell+1)} = x^{(\ell)} + F(x^{(\ell)})$$

则对任意 $\ell$，有：
$$\frac{\partial x^{(L)}}{\partial x^{(\ell)}} = I + \sum_{k=\ell}^{L-1} \frac{\partial F(x^{(k)})}{\partial x^{(\ell)}}$$

其中第一项 $I$ 确保梯度始终有分量直接从 $x^{(L)}$ 流回 $x^{(\ell)}$（"梯度高速公路"），不受 $F$ 的梯度消失影响。

**证明：** 对 $L-1$ 到 $\ell$ 反复应用链式法则：
$$
\begin{aligned}
\frac{\partial x^{(L)}}{\partial x^{(\ell)}} &= \frac{\partial x^{(L)}}{\partial x^{(L-1)}} \frac{\partial x^{(L-1)}}{\partial x^{(L-2)}} \cdots \frac{\partial x^{(\ell+1)}}{\partial x^{(\ell)}} \\
&= (I + \nabla F^{(L-1)}) (I + \nabla F^{(L-2)}) \cdots (I + \nabla F^{(\ell)}) \\
&= I + \nabla F^{(\ell)} + \nabla F^{(\ell+1)} + \cdots + \nabla F^{(L-1)} + \text{高阶交叉项}
\end{aligned}
$$

## 3.7 位置编码

### 3.7.1 绝对位置编码（Sinusoidal）

**定义 3.4（Sinusoidal 位置编码）**
$$\text{PE}(t, 2i) = \sin\left(\frac{t}{10000^{2i/d}}\right)$$
$$\text{PE}(t, 2i+1) = \cos\left(\frac{t}{10000^{2i/d}}\right)$$

$t:$ 位置索引，$i \in \{0, \ldots, d/2 - 1\}$ 维度索引。

**线性关系的性质：** 对固定偏移 $k$，$\text{PE}(t+k)$ 是 $\text{PE}(t)$ 的线性函数：
$$\begin{pmatrix} \text{PE}(t+k, 2i) \\ \text{PE}(t+k, 2i+1) \end{pmatrix} = \begin{pmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{pmatrix} \begin{pmatrix} \text{PE}(t, 2i) \\ \text{PE}(t, 2i+1) \end{pmatrix}$$

其中 $\omega_i = 1/10000^{2i/d}$。这是旋转矩阵——模型可通过学习线性变换捕获相对位置关系。

### 3.7.2 旋转位置编码（RoPE）

现代 LLM（Llama, GPT-NeoX, Mistral）使用 RoPE。

**思想：** 将位置编码**旋转**查询和键的向量，使注意力计算自动包含相对位置信息。

对 $x \in \mathbb{R}^d$ 划分为 $d/2$ 对 $(x_{2i-1}, x_{2i})$，每对乘以旋转矩阵：
$$f_{\{q,k\}}(x, t) = R_{\Theta_d}(t) W_{\{q,k\}} x$$

其中：
$$R_{\Theta_d}(t) = \text{diag}(R(t, \theta_1), R(t, \theta_2), \ldots, R(t, \theta_{d/2}))$$
$$R(t, \theta_i) = \begin{pmatrix} \cos(t\theta_i) & -\sin(t\theta_i) \\ \sin(t\theta_i) & \cos(t\theta_i) \end{pmatrix}$$

**核心性质：** 注意力分数只依赖相对位置：
$$(R(t, \theta_i) q_i)^\top (R(s, \theta_i) k_i) = q_i^\top R(s-t, \theta_i) k_i$$

**推导：** 利用旋转矩阵性质 $R(\theta)^\top = R(-\theta)$ 和 $R(a)R(b) = R(a+b)$：
$$(R(t)q)^\top (R(s)k) = q^\top R(t)^\top R(s)k = q^\top R(s-t)k$$

RoPE 不需要学习位置 embedding，支持更长的外推。Llama 3 将 RoPE $\theta$ 基设为 500,000（原始的 500 倍）以更好地支持 128K 上下文。

---

## 本章引用

1. Vaswani, A. et al. "Attention Is All You Need." NeurIPS, 2017.
2. Ba, J. L., Kiros, J. R., & Hinton, G. E. "Layer Normalization." arXiv, 2016.
3. Shazeer, N. "Fast Transformer Decoding: One Write-Head is All You Need." arXiv, 2019.
4. Ainslie, J. et al. "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." 2023.
5. Su, J. et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding." 2021.
6. He, K. et al. "Deep Residual Learning for Image Recognition." CVPR, 2016.
7. Xiong, R. et al. "On Layer Normalization in the Transformer Architecture." ICML, 2020.
