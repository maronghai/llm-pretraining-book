# 第2章 Tokenization与数据预处理（高年级本科生版）

> 目标读者：高年级本科生。从零理解 tokenizer 是什么、为什么需要、怎么工作。

---

## 2.1 为什么需要 Tokenization？

想象你要教计算机理解英语句子。计算机只能处理数字，所以我们需要把文本变成数字。

**三种可能的方案：**

**方案1：字母级**
"I love AI" → [9, 12, 15, 22, 5, ...]（26 个字母 → 26 个数字）
- 词表很小（26 个字母 + 标点 ≈ 100）
- 但 "I love AI" 需要 9 个 token，每个 token 信息太少

**方案2：词级**
"I love AI" → [I, love, AI] → [345, 8721, 143]（3 个 token）
- 语义完整
- 但词表太大（英语有 50 万+ 个词）
- 遇到不认识的词（OOV），模型只能当作 "unknown"

**方案3：子词级（最佳方案）**
"I love AI" → ["I", " love", " AI"] → [15496, 995, 143]
- 常见词保留完整
- 不认识的词拆成子词："unbelievable" → ["un", "believ", "able"]
- 词表大小适中（5-10 万）

**这就是 BPE（及其变体）做的事情——它是目前所有主流 LLM 使用的方案。**

## 2.2 BPE 是什么？一步一步看

### 2.2.1 BPE 训练过程：从零构建词表

假设我们有一个很小的语料，只有 3 个词：

```
"low"（出现 5 次）
"lowest"（出现 2 次）
"newer"（出现 3 次）
```

**目标：** 构建词表大小 = 10（包含特殊标记）

**第0步：** 初始化——将所有词拆成字母，加 `</w>` 标记结尾

```
low:      l o w </w>            (×5)
lowest:   l o w e s t </w>      (×2)
newer:    n e w e r </w>        (×3)
```

初始词表 = {l, o, w, e, s, t, n, r, `</w>`} = 9 个

**第1步：** 统计所有相邻对的频率

统计每相邻两个 token 出现的总次数：

| 对 | 出现次数 |
|----|---------|
| (l, o) | low:5 + lowest:2 = **7** |
| (o, w) | low:5 + lowest:2 = **7** |
| (w, `</w>`) | low:5 → 5 |
| (w, e) | lowest:2 → 2 |
| (e, s) | lowest:2 → 2 |
| (s, t) | lowest:2 → 2 |
| (t, `</w>`) | lowest:2 → 2 |
| (n, e) | newer:3 → 3 |
| (e, w) | newer:3 → 3 |
| (w, e) | newer:3 → 3 |
| (e, r) | newer:3 → 3 |
| (r, `</w>`) | newer:3 → 3 |

**最高频对：(l, o) 和 (o, w) 并列 7 次。选择 (l, o) → 合并为 "lo"**

新词表 = {l, o, w, e, s, t, n, r, `</w>`, lo}

语料更新——替换所有 (l, o) 为 lo：

```
low:      lo w </w>             (×5)
lowest:   lo w e s t </w>       (×2)
newer:    n e w e r </w>        (×3)
```

**第2步：** 再次统计

| 对 | 出现次数 |
|----|---------|
| (lo, w) | low:5 + lowest:2 = **7** |
| (w, `</w>`) | low:5 → 5 |
| (w, e) | lowest:2 → 2 |
| ... | ... |
| (n, e) | 3 |
| (e, w) | 3 |

**最高频对：(lo, w) → 合并为 "low"**

新词表 = {..., low}

```
low:      low </w>              (×5)
lowest:   low e s t </w>        (×2)
newer:    n e w e r </w>        (×3)
```

**第3步：** 统计

| 对 | 出现次数 |
|----|---------|
| (low, `</w>`) | 5 |
| (low, e) | 2 |
| (n, e) | 3 |
| (e, w) | 3 |
| (w, e) | 2 |
| (e, s) | 2 |
| ... | ... |

**最高频对：(n, e) 和 (low, `</w>`) 并列？选 (n, e) → "ne"**

好，你已经理解了基本过程。BPE 反复做三件事：计数、找最多、合并。直到词表达到目标大小。

### 2.2.2 BPE 编码：如何使用学好的词表

对新句子 "new low"：

1. 拆成字符：`n e w ▁ l o w`
2. 从左到右，查找词表中最长的匹配：
   - `n` → 在词表中，但继续看 `ne` → 也在（我们合并过），但 `new` → 可能在也可能不在
   - 假设 `new` 不在词表中，最长匹配是 `ne`，输出 `ne`
   - 剩下 `w ▁ l o w`，`w` → 在，输出 `w`
3. 最终：["ne", "w", "▁", "low"]（假设 "▁low" 也被合并过）

### 2.2.3 为什么 BPE 这么好？

**看这个例子：** 训练时模型从没见过 "unhappinessable" 这个词，但 BPE 能拆成：
```
"un" + "happiness" + "able"
```
三个曾独立出现的子词。模型学过 "un" 表示否定、"happiness" 是快乐名词、"able" 表示"能够"。组合起来 = "unhappinessable"（无法被快乐感染）。

这就是 BPE 的魔力——**组合已有知识处理新情况**。

## 2.3 WordPiece 和 Unigram

### 2.3.1 WordPiece（BERT 使用）

WordPiece 和 BPE 几乎一样，除了一个关键区别：

- **BPE**：合并出现频率最高的对
- **WordPiece**：合并互信息最高的对

**互信息？** 简单说就是："这两个字母同时出现，比各自单次出现的频率高多少？"

$$PMI = \log\frac{\text{两个字母一起出现的次数}}{\text{字母A出现次数} \times \text{字母B出现次数}}$$

为什么这个好？假设 "t" 和 "h" 经常一起出现，但 "t" 和 "h" 各自也出现很多。BPE 可能更早合并 "t"+"h" = "th"（因为它只看原始频率）；WordPiece 则判断 "th" 的共现是否"出人意料"得高。

### 2.3.2 Unigram LM（SentencePiece 的另一种模式）

思想不同：**把分词当成概率问题**。每个 token 有自己的概率，先暴力列出所有可能的分词，然后选概率最高的那个。

就像这样：输入 "newer" → 列出所有可能拆分：
- n e w e r
- ne w e r
- n e we r
- new er
- ...

每个拆分方式都有概率（各 token 概率相乘），选概率最高的。

### 2.3.3 SentencePiece——通用工具

Google 开发的 SentencePiece 库包装了 BPE 和 Unigram 两种方法。

**亮点：** 不需要先分词！传统中文/日文分词先按空格切分——但中文没有空格。SentencePiece 直接从原始字符训练，适合任意语言。

```python
# 用 SentencePiece 训练一个 tokenizer
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='my_data.txt',
    model_prefix='my_tokenizer',
    vocab_size=32000,     # 词表大小
    model_type='bpe'      # 或 'unigram'
)

# 使用
sp = spm.SentencePieceProcessor(model_file='my_tokenizer.model')
ids = sp.encode("Hello, how are you?")
text = sp.decode(ids)
```

## 2.4 各种 Tokenizer 对比

| 名字 | 用在哪个模型 | 词表大小 | 一句话描述 |
|------|-------------|---------|-----------|
| GPT-2 BPE | GPT-2, GPT-3 | 50,257 | 从字节开始，正则预分割 |
| GPT-4 BPE | GPT-4 | 100,256 | 同上，词表更大 |
| SentencePiece | Llama, T5 | 32k-128k | 不依赖空格，支持所有语言 |
| WordPiece | BERT | 30,000 | 用互信息选合并对，## 表示后缀 |
| Llama 3 BPE | Llama 3 | 128,256 | 最大词表之一 |

## 2.5 数据处理：LLM 训练的第一步

大模型训练需要海量数据。但 "更多数据" 不等同于 "更好的数据"。

### 2.5.1 数据流水线

```
原始数据（网页、书籍、论文……）
    ↓
第一步：清洗——移除 HTML 标签、广告脚本
    ↓
第二步：过滤——移除低质量、非目标语言的文档
    ↓
第三步：去重——移除重复文档
    ↓
第四步：分词——调用 tokenizer 转为 token ID
    ↓
第五步：打包——组合成固定长度序列（如 4096 tokens）
    ↓
最终数据 → 训练
```

### 2.5.2 去重——为什么重要？

估计 GPT-3 的 45TB 训练数据中，约 10-15% 是重复的。如果不去重，模型会在同样文本上浪费大量训练。

**精确去重：** 算每个文档的哈希值，一模一样的只留一个。

**模糊去重：** 两篇看起来不同但其实内容高度相似的文章（如同一新闻的不同版本）。用 MinHash 算法来检测。

### 2.5.3 数据混合——配方影响一切

训练数据来自不同来源：网页、书籍、代码、学术论文。它们的混合比例对模型能力有重大影响。

**一个典型配比（Llama 3 风格，总 15T tokens）：**
- 网页数据：约 50%
- 书籍/长文本：约 25%
- 代码数据：约 15%
- 学术/知识数据：约 10%

---

## 本章重点
1. **BPE** 是主流 tokenizer——从字母逐步合并高频对至目标词表大小
2. **Tokenization** 桥接文本世界与数字世界，是训练的第一步
3. **数据质量 > 数据数量**——清洗和去重比堆数据量更重要
4. **不同模型用不同 tokenizer**——GPT-2、BERT、Llama 各有设计取舍

## 本章引用
1. Sennrich, R. et al. "Neural Machine Translation of Rare Words with Subword Units." ACL 2016.
2. Kudo, T. & Richardson, J. "SentencePiece: A Simple and Language Independent Subword Tokenizer." EMNLP 2018.
3. Devlin, J. et al. "BERT: Pre-training of Deep Bidirectional Transformers." NAACL 2019.
4. Touvron, H. et al. "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv 2023.
