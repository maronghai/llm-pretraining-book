# 第2章 Tokenization与数据预处理（研究生/研究员版）

> 目标读者：研究生、AI研究员。本章聚焦子词分割的数学原理、概率建模与经济分析。

---

## 2.1 语言建模的数据基础

### 2.1.1 自回归语言建模目标

给定语料库 $\mathcal{D} = \{\boldsymbol{x}^{(1)}, \boldsymbol{x}^{(2)}, \ldots, \boldsymbol{x}^{(M)}\}$，每个 $\boldsymbol{x}^{(i)} = (x_1, \ldots, x_{T_i})$ 为 token 序列。自回归语言模型（AR-LM）最大化：
$$\mathcal{L}(\theta) = \sum_{i=1}^M \sum_{t=1}^{T_i} \log p_\theta(x_t^{(i)} \mid x_{<t}^{(i)})$$

等价于最小化负对数似然（NLL）：
$$\mathcal{L}_{\text{NLL}}(\theta) = -\sum_{i=1}^M \sum_{t=1}^{T_i} \log p_\theta(x_t^{(i)} \mid x_{<t}^{(i)})$$

### 2.1.2 Token化的必要性

字符级建模的困境：
- 对英语，字符集仅 26+，但上下文短（~10 字符/词），有效上下文严重受限
- 字符序列到语义映射高度多对一：相同语义的字符排列差异大

词级建模的困境：
- 词表规模 $|\mathcal{V}|$ 巨大（英语 $>50$ 万词），导致输出层 softmax 计算量 $O(|\mathcal{V}|d)$ 过高
- 基于频率 $f(w)$ 的长尾问题：大量词频次极低（Zipf 定律），参数无法充分学习
- 未见词（OOV）问题

**Zipf 定律形式化：** 在自然语言中，词 $w$ 的频率 $f(w)$ 与其排名 $r(w)$ 满足：
$$f(w) \propto \frac{1}{r(w)^\alpha}$$
其中 $\alpha \approx 1$（对英语）。

**推导：** 若 $f(w) = C \cdot r(w)^{-1}$，则总频率 $\sum_{r=1}^{|V|} C/r \approx C \ln |V| = 1$，故 $C \approx 1/\ln |V|$。Top-K 词的累积频率为 $\sum_{r=1}^K 1/(r \ln |V|) \approx (\ln K)/(\ln |V|)$。当 $|V| = 10^5$ 时，前 1000 词覆盖约 $(\ln 1000)/(\ln 10^5) = 6.91/11.51 \approx 60\%$。

## 2.2 字节对编码（BPE）

### 2.2.1 算法形式化

**输入：** 语料文本，词表大小 $k$，特殊 token 集 $\mathcal{S}$
**输出：** 词表 $\mathcal{V} \supseteq \mathcal{S} \cup \{\text{所有字符}\}$

**算法 2.1（BPE, Sennrich et al., 2016）**

**初始化：** $\mathcal{V} \gets \mathcal{S} \cup \{\text{所有单字节/字符}\}$，将语料中的每个词拆分为字符序列加句尾标记 `</w>`：
$$\text{word} \to (c_1, c_2, \ldots, c_L, \texttt{</w>})$$

**迭代合并：** 对 $t = 1$ 到 $(k - |\mathcal{S}| - |\text{字符集}|)$：
1. 统计所有相邻 token 对 $(a, b)$ 的频率：
   $$\text{count}(a, b) = \sum_{\text{序列 } s} \sum_{i=1}^{|s|-1} \mathbb{1}\{s_i = a, s_{i+1} = b\}$$
2. 找到全局频率最高的对：
   $$(a^*, b^*) = \arg\max_{a,b} \text{count}(a, b)$$
3. 创建新 token $t = a^* + b^*$，$\mathcal{V} \gets \mathcal{V} \cup \{t\}$
4. 将语料中所有 $(a^*, b^*)$ 替换为 $t$

**终止条件：** 达到目标词表大小 $k$。

### 2.2.2 合并过程的数学结构

BPE 的合并过程可视为构建一棵**合并树** $T = (V, E)$：
- 叶节点为单字符
- 每个内部节点 $v$ 代表一次合并，其子节点 $l(v), r(v)$ 分别为左右子 token
- 词表 $\mathcal{V}$ 对应树的节点集

**定理 2.1（合并的不可逆性）** BPE 合并是确定性的贪婪过程。一旦 $(a,b)$ 被合并，任何后续合并都不能拆分该对。这意味着对于任意不在 $\mathcal{V}$ 中的 token 串，解码是**分词竞争**问题。

**证明：** 算法不保留分词备选，只保留最终分词结果。因此 BPE 分词对给定文本的输出是唯一的（确定性），但这种确定性与最优分词之间的差距可能较大。

### 2.2.3 BPE 编码与解码

**编码过程：** 对输入文本：
1. 将文本分词（按空格或 BPE 的 pre-tokenize 规则）
2. 对每个词，从字符开始，反复应用合并规则（按训练阶段学习到的合并优先级）
3. 以最长匹配优先原则进行

**解码过程：** 简单地将 token 序列拼接，移除 `</w>` 标记。

**例 2.1（BPE 的完整流程）** 假设语料包含 "low", "lower", "newest"，合并到词表大小 10：

初始词表：$\{a, \ldots, z, \texttt{</w>}\}$

**步 1：** 统计所有相邻对
- `("l", "o")` 在 "low" 中出现 1 次，"lower" 中出现 1 次 → 2
- `("o", "w")` 在 "low" 中出现 1 次，"lower" 中出现 1 次 → 2
- `("n", "e")` 在 "newest" 中出现 1 次 → 1
- `("e", "w")` 在 "newest" 中出现 1 次 → 1
- 假设 `("l", "o")` = `("o", "w")` = 2 并列，选 `("l", "o")` ← 合并

新 token `"lo"`，词表：$\{a, \ldots, z, \texttt{</w>}, \text{lo}\}$
语料更新：`l o w` → `lo w`

**步 2：** 重新统计
- `("lo", "w")`：2 次 → 最高
新 token `"low"`，词表：$\{a, \ldots, z, \texttt{</w>}, \text{lo}, \text{low}\}$

**步 3：** `("e", "w")` 在 "newest" 中 1 次，"lower" 中现在为 `low e r </w>` → `("e", "w")` 不出现
- `("n", "e")` ← "newest" ← 1
- `("e", "s")` ← "newest" ← 1
- 继续...

**注意平衡：** $k$ 过小 → 序列太长，训练效率低；$k$ 过大 → embedding 矩阵 $E \in \mathbb{R}^{k \times d}$ 太大，且长尾词学不好。

## 2.3 WordPiece 与 Unigram LM

### 2.3.1 WordPiece

WordPiece（Schuster & Nakajima, 2012）与 BPE 的核心区别在于合并选择标准：
- BPE：最大频率对 $\max \text{count}(a,b)$
- WordPiece：最大互信息对 $\max \text{PMI}(a,b)$

$$\text{PMI}(a,b) = \log \frac{p(a, b)}{p(a) p(b)} \approx \log \frac{\text{count}(a, b) \cdot N}{\text{count}(a) \cdot \text{count}(b)}$$

其中 $N$ 为总 token 对计数。

**优势：** PMI 选择的是统计上最"出人意料"的共现，而非最频繁的共现。这避免了合并高频但无意义的字符对（如常出现在一起的字母但本应分开）。

### 2.3.2 Unigram Language Model Tokenizer

**思想：** 将分词视为概率建模问题。假设每个 token 是独立抽取的，词的似然为所有可能分词的边际概率。

给定词表 $\mathcal{V}$，对文本 $\boldsymbol{x}$，分词 $\boldsymbol{t} = (t_1, \ldots, t_m)$ 的概率：
$$p(\boldsymbol{t}) = \prod_{j=1}^m p(t_j)$$

其中 $\sum_{t \in \mathcal{V}} p(t) = 1$。对给定的 $\boldsymbol{x}$，最优分词是：
$$\boldsymbol{t}^* = \arg\max_{\boldsymbol{t} \in \text{Seg}(\boldsymbol{x})} \prod_{j=1}^m p(t_j)$$

等价于最小化负对数似然：
$$\boldsymbol{t}^* = \arg\min_{\boldsymbol{t} \in \text{Seg}(\boldsymbol{x})} \sum_{j=1}^m -\log p(t_j)$$

**Viterbi 解码：** 这等价于在 DAG 上找最短路径，可用动态规划 $O(L|\mathcal{V}|)$ 求解。

**词表学习（EM 算法）：**
1. **E 步：** 给定当前词表，用 Viterbi 找到最优分词
2. **M 步：** 极大似然估计 $p(t) = \frac{\text{count}(t)}{\sum_{t' \in \mathcal{V}} \text{count}(t')}$
3. **剪枝：** 移除 $p(t)$ 最低的 token（通常每次移除 20% 或固定数量），直到词表达目标大小

**损失函数：** 给定语料，词表 $\mathcal{V}$ 的似然：
$$\mathcal{L}(\mathcal{V}) = \sum_{\boldsymbol{x} \in \mathcal{D}} \log \sum_{\boldsymbol{t} \in \text{Seg}(\boldsymbol{x})} \prod_{j=1}^{|\boldsymbol{t}|} p(t_j)$$

原始 Unigram LM 直接优化此边际似然（通过 EM）。

## 2.4 Tokenizer 的统计分析

### 2.4.1 序列长度压缩率

设字符级序列长度为 $L_c$，BPE 分词后序列长度为 $L_t$。压缩率 $\rho = L_c / L_t$。

**BPE 合并轮次与压缩率关系：** 设每轮合并可消除一个 token，经过 $m$ 轮合并后，序列长度约降至 $L_t \approx L_c - m$（近似，因为合并也创建了新 token 供后续合并）。

实际压缩率受语料特性影响较大：
- 英语：$\rho \approx 4-5$（GPT-2 BPE 词表 50257）
- 中文：$\rho \approx 1.5-2.5$（因单汉字即含语义）
- 代码：$\rho \approx 3-4$

### 2.4.2 词表大小与模型大小的关系

设 $d$ 为隐藏维度，$V$ 为词表大小：
- Embedding 矩阵参数：$V \times d$（输入）+ $V \times d$（输出，若 tie embedding）
- 输出层计算量（softmax）：$V \times d$ 乘加/步

GPT-2 参数：$V=50257$, $d=768$：
- Embedding 层：$50257 \times 768 \times 2 \approx 77\text{M}$ 参数，占 1.5 亿参数模型的 51%

这解释了为什么词表大小的选择需要在**表示粒度**与**参数量**之间权衡。

### 2.4.3 Tiktoken——现代 BPE 实现

OpenAI 的 tiktoken 用正则表达式预分割（GPT-4 模式）：
- 英语/数字/标点 → 保留
- 空白 → 折叠
- 非英语文本 → 逐字节

GPT-4 词表大小 100,256（2023），Llama 3 词表 128,256（2024）。

## 2.5 数据预处理与质量过滤

### 2.5.1 数据混洗与去重

**MinHash 去重（Broder, 1997）：** 对文档 $d$，计算其 $k$ 个 shingle（连续 $n$-gram 的哈希值集合）的 MinHash 签名，使两文档的 Jaccard 相似度 $\approx$ 签名相等的概率。

**Jaccard 相似度：** $J(A,B) = \frac{|A \cap B|}{|A \cup B|}$

**MinHash 签名：** 取 $h$ 个独立哈希函数 $\{h_1, \ldots, h_h\}$，文档 $d$ 的签名为：
$$\text{sig}(d) = (\min_{x \in \text{shingles}(d)} h_1(x), \ldots, \min_{x \in \text{shingles}(d)} h_h(x))$$

**定理 2.2** $\mathbb{P}(\text{sig}(d)_i = \text{sig}(d')_i) = J(d,d')$

**证明：** $\min_{x \in A} h(x) = \min_{x \in B} h(x)$ 当且仅当 $h$ 在 $A \cup B$ 上的最小值在 $A \cap B$ 中。对 均匀随机的 $h$，概率为 $|A \cap B| / |A \cup B|$。

### 2.5.2 温度采样与数据混合

不同源数据的混合比例对模型质量影响显著。设来源 $s \in \{1, \ldots, S\}$，数据量 $N_s$，采样概率 $p_s \propto N_s^{\alpha}$，$\alpha \in [0, 1]$。

- $\alpha = 1$：自然比例（高资源内容主导）
- $\alpha = 0$：均匀采样（稀有数据过采样）
- $\alpha = 0.3-0.5$：常用范围（GPT-3 用 $\alpha=0.3$）

---

## 本章引用

1. Sennrich, R., Haddow, B., & Birch, A. "Neural Machine Translation of Rare Words with Subword Units." ACL, 2016.
2. Schuster, M. & Nakajima, K. "Japanese and Korean Voice Search." ICASSP, 2012.
3. Kudo, T. "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates." ACL, 2018.
4. Kudo, T. & Richardson, J. "SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing." EMNLP, 2018.
5. Broder, A. Z. "On the Resemblance and Containment of Documents." Compression and Complexity of Sequences, 1997.
6. Raffel, C. et al. "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." JMLR, 2020.
