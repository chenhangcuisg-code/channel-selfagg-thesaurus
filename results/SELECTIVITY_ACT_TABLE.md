# 5.5.4 指标③ — 数据集归一专一度 selectivity (口径: 每 channel **top-1 激活** token, 激活值最大)

**定义**: 对每个 channel, 取其**激活值最大**的 token (neuron_analysis rank-1)。
sel(ch) = (该 token 在本 channel 高激活的次数) / (该 token 在 400 条 selfgen 回答里的总出现数, tokenizer strip 对齐), clamp≤1。
跨模块平均(mean) + max; n=channel 数。

| 模型 | mean(全部) | mean(去one-off) | max | best module(mean) | one-off占比 | 最强锁定证据(sel=1,max num) | maxsel来源(噪声) |
|---|---|---|---|---|---|---|---|
| Llama3-8B | 0.2285 | 0.0802 | 1.0 | V (0.2552) | 0.7403 | V:mar 12/9 | K:Jul 1/1 |
| Llama3-1B | 0.2047 | 0.0815 | 1.0 | V (0.234) | 0.7194 | K:highest 4/4 | K:-page 1/1 |
| Gemma3-1B | 0.1759 | 0.102 | 1.0 | layer_output (0.1977) | 0.7216 | Q:W 5/4 | K:categorization 1/1 |
| Gemma3-4B | 0.1703 | 0.0752 | 1.0 | layer_output (0.2002) | 0.7192 | O:sea 7/5 | K:emphasizes 1/1 |
| Qwen3-1.7B | 0.3407 | 0.2676 | 1.0 | V (0.401) | 0.5869 | K:<think> 400/400 | K:ance 1/1 |
| Qwen3-8B | 0.3317 | 0.2495 | 1.0 | V (0.3965) | 0.6034 | O:helpful 400/400 | K::// 1/1 |

## 读法 (诚实口径说明)

1. **这个口径被稀有词主导**: top-1 *激活值最大* 的 token 有 **60–74%** 是数据集里**只出现一次**的 one-off 稀有词 (frac_num1 列)。对它们 sel=1/den(den 小)→ 把 mean(0.17–0.34) 抬高。**去掉 one-off 后 mean 腰斩到 0.08–0.27**(mean去one-off列)。
2. **max=1.0 全模型成立, 但来自噪声**: 最后一列 maxsel 来源全是 `X 1/1`(Jul/-page/ance/://…)——一次性稀有词偶然成为某 channel 的最高激活, 非真专一。
3. **真专一证据看『最强锁定』列** (sel=1.0 且 num 最大, 即高频词被 channel 每次完美锁定):
   - **Qwen3-1.7B: `<think>` 400/400**、**Qwen3-8B: `helpful` 400/400** —— 真正的『专属 channel』: 该 token 每次出现, 这个 channel 必是其最高激活。
   - Llama/Gemma 最强锁定仅 `highest 4/4`、`sea 7/5`、`mar 12/9`(num 很小)→ 高频词完美锁定的证据弱。
4. **Qwen 系显著更专一**: mean(去one-off) 0.25–0.27 vs Llama/Gemma 0.08–0.10。与近义聚合/frequency 口径一致 (Qwen tokenizer 词形更完整, 激活集中到单一 form; Llama/Gemma BPE 把同词切多 form 摊薄)。best module 也一致(Qwen=V/layer_output)。

> 注: 个别『最强锁定』num>den (如 W 5/4, sea 7/5) 是 strip-form 计数与 tokenizer 分母的对齐边缘 (full_neuron_token_stats 跨 sub-form 合并计数略多), 已被 clamp≤1 吸收; Qwen 的 400/400 干净无此问题。
> 对照: 若改用 frequency 口径(主导 token=高激活次数最多, 见 selectivity.py)则 mean=0.046–0.23 且强证据为 <think> 400/400 等——更稳, 不被 one-off 噪声主导。
