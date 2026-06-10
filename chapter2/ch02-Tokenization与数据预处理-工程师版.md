# 第2章 Tokenization与数据预处理（高级ML工程师版）

> 目标读者：高级ML工程师。聚焦实践——BPE/WordPiece/SentencePiece 实现细节、工程权衡。

---

## 2.1 为什么需要 Tokenizer？

**核心问题：** 神经网络的输入和输出必须是固定大小的向量，但文本长度不固定。

**Tokenization** 将文本分割为子词单元，平衡以下取舍：

| 粒度 | 优点 | 缺点 |
|------|------|------|
| 字符级 | 词表最小（~100），无 OOV | 序列极长，上下文建模困难 |
| 词级 | 语义完整 | 词表巨大（$>50$万），OOV 问题 |
| **子词级** | 适中的词表和序列长度，覆盖 OOV | 实现复杂 |

**OOV（Out-of-Vocabulary）：** 训练时未见过的词。子词 tokenizer 能将 OOV 词拆成已知子词，消除此问题。

## 2.2 BPE（字节对编码）

### 2.2.1 算法流程

**训练阶段：**
1. 将语料中每个词拆成字符序列 + `</w>` 结尾标记
2. 统计所有相邻 token 对的出现频率
3. 合并频率最高的一对为新 token
4. 重复步骤 2-3 直到词表达目标大小

**推理（编码）阶段：**
1. 将输入文本按空格分词（pre-tokenization）
2. 对每个词，从字符级开始，按合并顺序依次合并
3. 输出 token 序列

### 2.2.2 GPT-2 BPE 的具体细节

OpenAI 的 GPT-2 使用 BPE，但有几点关键差异：

1. **字节级 BPE：** 基础词表不是字符而是字节（256 个 byte）。这保证任何 Unicode 字符都能被表示（不管语言）

2. **正则表达式分裂：** 使用正则模式在 BPE 之前预分词：
   ```
   '(?:[sdmt]|ll|ve|re)| ?\w+| ?\W+|\s+'  # GPT-2 模式
   ```

3. **词表大小：** 50,257 = 50,256 BPE tokens + 1 特殊 token

**例 2.1（GPT-2 BPE 编码结果）**
- 输入："Hello world!"
- 分词结果：`['Hello', ' world', '!']` → token IDs：`[15496, 995, 0]`

注意 " world" 前有空格——GPT-2 tokenizer 将空格作为词的一部分，这使得模型能在无显式分隔的情况下学习词边界。

### 2.2.3 编程级 BPE 理解

```python
# BPE 合并的简化实现
def learn_bpe(corpus: list[str], num_merges: int, vocab: set) -> dict:
    merges = {}
    for i in range(num_merges):
        pair_freqs = {}
        for word, freq in corpus:
            symbols = word.split()  # 空格分隔的 token 序列
            for j in range(len(symbols) - 1):
                pair = (symbols[j], symbols[j+1])
                pair_freqs[pair] = pair_freqs.get(pair, 0) + freq

        best_pair = max(pair_freqs, key=pair_freqs.get)
        new_token = best_pair[0] + best_pair[1]
        vocab.add(new_token)
        merges[best_pair] = i

        # 融合语料中所有出现
        for idx, (word, freq) in enumerate(corpus):
            if best_pair[0] + ' ' + best_pair[1] in word:
                corpus[idx] = word.replace(best_pair[0] + ' ' + best_pair[1],
                                          best_pair[0] + best_pair[1])
    return merges
```

## 2.3 SentencePiece

Google 的 SentencePiece（Kudo & Richardson, 2018）提供了 BPE 和 Unigram 两种模式，具备以下特性：

1. **原始文本输入：** 不需要预分词（不依赖空格），对中文/日文等无空格语言更友好
2. **字节回退：** 未知字符用 `<0xXX>` 字节级 token 表示
3. **反向兼容：** `\n`、`\t` 等特殊字符在分词中保留

### SentencePiece 配置要点

Unigram 模式（Llama 系列使用）：
```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='llama_tokenizer',
    vocab_size=128000,
    model_type='unigram',      # BPE 或 unigram
    character_coverage=1.0,    # 覆盖所有字符
    bos_id=1, eos_id=2,
    pad_id=0, unk_id=3,
    split_by_whitespace=False, # 不依赖空格分词
    byte_fallback=True,        # 字节级回退
    max_sentence_length=8192
)
```

## 2.4 常见 Tokenizer 参数对比

| 模型 | 算法 | 词表大小 | 特点 |
|------|------|---------|------|
| GPT-2 / GPT-3 | Byte-Level BPE | 50,257 | 字节级，正则预分割 |
| GPT-4 / GPT-4o | BPE (tiktoken) | 100,256 | 改进版，cl100k_base |
| LLaMA / Llama 2 | SentencePiece (BPE) | 32,000 | 不依赖空格 |
| Llama 3 | SentencePiece (BPE) | 128,256 | 大幅扩展，GPT-4 级别 |
| BERT | WordPiece | 30,000 | PMI 选择合并，## 前缀 |
| RoBERTa | Byte-Level BPE | 50,000 | 用 BPE 代替 WordPiece |
| T5 | SentencePiece (Unigram) | 32,000 | 双向，T5Tokenizer |

## 2.5 数据预处理工程实践

### 2.5.1 数据清洗流水线

```
原始数据
    ↓
HTML 解析（去标签，保留文本）
    ↓
语言检测（去除非目标语言）
    ↓
质量过滤（PPL 阈值、文档长度过滤）
    ↓
去重（MinHash + LSH）
    ↓
毒性过滤
    ↓
PII 脱敏（邮箱、电话、IP 地址替换）
    ↓
分词器编码
    ↓
token ID 序列 → 训练数据
```

### 2.5.2 去重技术

**精确去重：** 文档哈希（SHA256 等），完全相同的文档只留一份。这对 Common Crawl 等网络语料至关重要——可能有 $10\%$ 以上的精确重复。

**模糊去重——MinHash：**

对文档提取 $n$-gram 特征集（通常 $n=5$ 或 $n=13$），用 MinHash 近似计算 Jaccard 相似度。

工程实现步骤：

1. **Shingling：** 将文档转为 $k$-gram 集合（$k=5$ 字符级或 $k=13$ token 级）
2. **MinHashing：** 用 $h=128$ 个独立哈希函数，每文档得到一个 $h$ 维签名
3. **LSH（局部敏感哈希）：** 将 $h$ 维签名分为 $b$ 个 band（每个 band $r=h/b$ 行），每个 band 输入哈希桶。两个文档在任一 band 签名相同→成为候选对
4. **候选对检查：** 对候选对计算精确 Jaccard，相似度超过阈值（如 $0.8$）则去重

**计算效率：** 对百万级文档，$h=128$、$b=16$、$r=8$ 可并行计算，显著减少比较次数。

### 2.5.3 数据混合策略

多数据源的混合采样是决定模型行为的关键因素。

```python
# 数据混合权重示例（Llama 3 风格）
data_sources = {
    'web':      {'tokens': 12e12, 'weight': 0.60},
    'books':    {'tokens': 3e12,  'weight': 0.20},
    'code':     {'tokens': 1.5e12, 'weight': 0.15},
    'academic': {'tokens': 0.5e12, 'weight': 0.05},
}
# 采样概率 ∝ tokens^α，通常 α ≈ 0.3-0.5
# α=0 → 均匀采样，α=1 → 自然比例
```

### 2.5.4 Tokenizer 训练注意事项

1. **样本选择：** Tokenizer 应只从高质量语料训练。Grill 等人（2023）证明 tokenizer 的词表偏好随训练数据变化
2. **训练数据量：** 通常需要 $10$ GB 以上文本稳定词表
3. **保护列表：** 某些模式不应合并（如日期格式、URL、数字）

### 2.5.5 Embedding 初始化

词表大小与初始化的关系。对 embedding 矩阵 $E \in \mathbb{R}^{V \times d}$，常用初始化：
$$\mathcal{N}(0, \sigma^2), \quad \sigma = 1/\sqrt{d}$$

但 GPT-2 使用截断正态分布 $\mathcal{N}(0, 0.02)$，Llama 系列使用 $\mathcal{N}(0, 0.02)$ 或 $\mathcal{N}(0, 1/\sqrt{d})$。

---

## 本章引用

1. Sennrich, R. et al. "Neural Machine Translation of Rare Words with Subword Units." ACL 2016.
2. Kudo, T. & Richardson, J. "SentencePiece." EMNLP 2018.
3. Radford, A. et al. "Language Models are Unsupervised Multitask Learners." OpenAI 2019.
4. Devlin, J. et al. "BERT: Pre-training of Deep Bidirectional Transformers." NAACL 2019.
5. Touvron, H. et al. "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv 2023.
6. Brown, T. B. et al. "Language Models are Few-Shot Learners." NeurIPS 2020.
