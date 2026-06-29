#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""近义词聚合 (group-based) K-sweep.

针对你的两点要求:
  a. 扫 top-K in {10,20,30,50}, 看哪个最能体现近义词聚合;
  b. 两种聚合: (1) mean-all = 所有 module/layer 文件一起平均;
              (2) best-module = 取近义聚合最强的单个模块 (module 粒度, 如 K/Q/V/O/...).

指标 (条件于'近义词在同一 group', 已排除 BPE 碎片 in_wordnet=False):
  frac_merged    : 落在 size>=2 近义 group 里的真实词 / 真实词总数  (被聚合词占比)
  avg_multi_size : size>=2 group 的平均大小 (近义组平均含几个词)
  frac_fragment  : is_word 但非 WordNet 真实词 (碎片) 占比 — 诊断用

用法:
  python group_metric_sweep.py --in_dir <batch_...-en> --model <m> \
      --out sweep_<m>.json [--ks 10,20,30,50] [--limit_files N --limit_channels N]
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path
import thesaurus_grouping as tg
from thesaurus_grouping import (channel_tokens, channel_tokens_ctx, wordnet_group_metrics,
                                encoder_group_metrics, encoder_group_metrics_multi,
                                super_group_metrics, load_super_table,
                                parse_layer_module, _init_wordnet, is_word,
                                clean, in_wordnet, _synset_lemma_sets, _SYN_CACHE)


def _module_of(fname: str) -> str:
    m, _ = parse_layer_module(fname)
    return m or "?"


def run(in_dir: Path, model: str, out: Path, ks, limit_files, limit_channels,
        method="wordnet", expand=True, enc=None, thes_table=None, ctx=False, super_table=None):
    use_table = bool(thes_table)
    if method == "super":
        load_super_table(super_table)           # {word: dominant lexname}, 纯查表
        if thes_table:                          # ctx 还原仍需 in_wordnet 判碎片
            tg.load_thesaurus_table(thes_table)
        else:
            _init_wordnet()
    elif use_table:
        tg.load_thesaurus_table(thes_table)     # 纯查表, 零 WordNet 文件访问
    else:
        _init_wordnet()
    tg._WN_EXPAND = expand
    files = sorted(in_dir.glob("*_neuron_analysis.json"))
    if limit_files:
        files = files[:limit_files]
    kmax = max(ks)
    print(f"[{model}] {len(files)} files, K={ks}, method={method}, expand={expand}", flush=True)

    # prewarm: 收集 top-kmax 词桶 (含碎片), 一次性建 synset 缓存
    vocab = set()
    parsed = []                      # (module, [list of channel top-kmax token lists])
    skipped = []                     # 读不动的文件 (Lustre OST 坏块 etc) -> 显式记录, 不静默
    n_recovered = [0]                # ctx 还原成功的碎片计数 (list 包装以便闭包内修改)
    top1_sum = defaultdict(float); top1_n = defaultdict(int); top1_max = defaultdict(float)  # 按 module 的 top-1 token 频率
    import signal as _sig
    class _ReadTimeout(Exception): pass
    def _alarm(sig, frm): raise _ReadTimeout()
    _has_alarm = hasattr(_sig, "SIGALRM")
    for f in files:
        mod = _module_of(f.name)
        try:
            if _has_alarm:
                _sig.signal(_sig.SIGALRM, _alarm); _sig.alarm(30)   # 30s/文件上限
            blob = json.loads(f.read_text(encoding="utf-8"))
            if _has_alarm: _sig.alarm(0)
        except (_ReadTimeout, OSError, Exception) as e:
            if _has_alarm: _sig.alarm(0)
            skipped.append((f.name, type(e).__name__))
            print(f"[{model}] SKIP {f.name}: {type(e).__name__} {str(e)[:80]}", flush=True)
            continue
        sentences = None
        if ctx:                                       # 加载配套 sentence 文件用于碎片还原
            sf = f.with_name(f.name.replace("_neuron_analysis.json", "_sentence.json"))
            try:
                if _has_alarm:
                    _sig.signal(_sig.SIGALRM, _alarm); _sig.alarm(30)
                sentences = json.loads(sf.read_text(encoding="utf-8")).get("sentences")
                if _has_alarm: _sig.alarm(0)
            except Exception:
                if _has_alarm: _sig.alarm(0)
                sentences = None                      # 缺句子文件 -> 退化为不还原
        ntt = blob.get("neuron_top_tokens", {})
        ch_ids = list(ntt.keys())
        if limit_channels:
            ch_ids = ch_ids[:limit_channels]
        ch_lists = []
        for ch in ch_ids:
            if ctx:
                toks, nrec = channel_tokens_ctx(ntt[ch], kmax, sentences)
                n_recovered[0] += nrec
            else:
                toks = channel_tokens(ntt[ch], kmax)        # 取最大 K, 后面切片
            if len(toks) < 5:
                continue
            ch_lists.append(toks)
            t1, _nraw = tg.channel_top1_freq(ntt[ch])       # top-1 token 频率 (raw, K 无关)
            top1_sum[mod] += t1; top1_n[mod] += 1
            top1_max[mod] = max(top1_max[mod], t1)
            for t in toks:
                c = clean(t).lower()
                if is_word(clean(t)):
                    vocab.add(c)
        parsed.append((mod, ch_lists))
        del blob, ntt
    if skipped:
        print(f"[{model}] WARNING skipped {len(skipped)}/{len(files)} unreadable files: {skipped}", flush=True)
    print(f"[{model}] prewarm {len(vocab)} word tokens ... ctx={ctx} recovered_fragments={n_recovered[0]}", flush=True)
    if not use_table:                            # 查表模式无需 _SYN_CACHE 预热
        for t in vocab:
            if t not in _SYN_CACHE:
                _SYN_CACHE[t] = _synset_lemma_sets(t)

    if method == "encoder" and enc is not None:  # 一次性大批量编码全部真实词 -> 缓存, 之后零forward
        import thesaurus_grouping as _tg
        real_words = sorted({w for w in vocab if _tg.in_wordnet(w)})
        nc = _tg.prewarm_encoder_cache(real_words, enc, batch_size=8192)
        print(f"[{model}] encoder cache prewarmed {nc} distinct words (total cache={len(_tg._EMB_CACHE)})", flush=True)

    # top-1 token 频率: 按 module 平均, 再跨模块平均 + 取 max 模块 (K 无关)
    t1_per_mod = {m: round(top1_sum[m] / top1_n[m], 4) for m in top1_sum if top1_n[m]}
    t1_max_mod = {m: round(top1_max[m], 4) for m in top1_max}
    _t1_best = max(t1_per_mod, key=lambda m: t1_per_mod[m]) if t1_per_mod else None
    top1_freq = {
        "mean_all": round(sum(top1_sum.values()) / sum(top1_n.values()), 4) if sum(top1_n.values()) else 0.0,
        "per_module_mean": t1_per_mod,
        "best_module": _t1_best,
        "best_module_mean": t1_per_mod.get(_t1_best, 0.0),
        "per_module_max": t1_max_mod,
        "max_all": round(max(top1_max.values()), 4) if top1_max else 0.0,
    }

    result = {"model": model, "ks": ks, "method": method, "expand": expand,
              "ctx": ctx, "n_recovered": n_recovered[0],
              "n_files": len(files), "n_skipped": len(skipped),
              "skipped": skipped, "top1_freq": top1_freq, "by_k": {}}
    ENC_THRESHS = (0.4, 0.45, 0.5)
    for K in ks:
        # 全局累加 + 按 module 累加
        if method == "encoder":
            # 多阈值: 每个 thresh 一套 glob/by_mod 累加器
            eglob = {th: defaultdict(float) for th in ENC_THRESHS}; glob_n = 0
            eby_mod = {th: defaultdict(lambda: defaultdict(float)) for th in ENC_THRESHS}
            by_mod_n = defaultdict(int)
            emaxgrp = {th: defaultdict(int) for th in ENC_THRESHS}   # 真实最大 group (整数)
            emaxng = {th: defaultdict(int) for th in ENC_THRESHS}    # 单 channel 最大真近义组数
            eg_nwith = {th: 0 for th in ENC_THRESHS}                 # 有>=1个size>=2组的 channel 数
            for mod, ch_lists in parsed:
                for toks in ch_lists:
                    sub = toks[:K]
                    if len(sub) < 2:
                        continue
                    mm = encoder_group_metrics_multi(sub, enc, ENC_THRESHS)
                    glob_n += 1; by_mod_n[mod] += 1
                    for th in ENC_THRESHS:
                        m = mm[round(th, 2)]
                        emaxgrp[th][mod] = max(emaxgrp[th][mod], int(m["max_multi_size"]))
                        emaxng[th][mod] = max(emaxng[th][mod], int(m["n_multi_groups"]))
                        if m["n_multi_groups"] >= 1:
                            eg_nwith[th] += 1
                        for key in ("frac_merged", "avg_multi_size", "frac_fragment",
                                    "n_words", "n_multi_groups", "max_multi_size",
                                    "n_groups_collapsed"):
                            eglob[th][key] += m[key]; eby_mod[th][mod][key] += m[key]

            def _avg(d, n):
                return {k: round(v / n, 4) for k, v in d.items()} if n else {}
            by_thresh = {}
            for th in ENC_THRESHS:
                mean_all = _avg(eglob[th], glob_n)
                # 口径(b): 只在'有近义组'的 channel 上平均 (分子相同, 分母换 nwith)
                nw = eg_nwith[th]
                mean_grouponly = {k: round(v / nw, 4) for k, v in eglob[th].items()} if nw else {}
                per_mod = {mod: _avg(eby_mod[th][mod], by_mod_n[mod]) for mod in eby_mod[th]}
                best_mod = max(per_mod, key=lambda mm: per_mod[mm].get("frac_merged", 0)) if per_mod else None
                _gc_best = max(per_mod, key=lambda mm: per_mod[mm].get("n_groups_collapsed", 0)) if per_mod else None
                by_thresh[str(round(th, 2))] = {
                    "mean_all": mean_all, "best_module": best_mod,
                    "mean_grouponly": mean_grouponly,
                    "n_channels_with_group": nw,
                    "best_module_metrics": per_mod.get(best_mod, {}), "per_module": per_mod,
                    "n_groups_collapsed_mean_all": mean_all.get("n_groups_collapsed"),
                    "n_groups_collapsed_best_module": _gc_best,
                    "n_groups_collapsed_best_module_value": per_mod.get(_gc_best, {}).get("n_groups_collapsed"),
                    "max_group_size_int_all": max(emaxgrp[th].values()) if emaxgrp[th] else 0,
                    "max_group_size_int_per_module": dict(emaxgrp[th]),
                    "max_n_multi_groups_all": max(emaxng[th].values()) if emaxng[th] else 0,
                    "max_n_multi_groups_per_module": dict(emaxng[th])}
            result["by_k"][str(K)] = {"n_channels": glob_n, "by_thresh": by_thresh}
            line = "  ".join(f"th{th}:fm={by_thresh[str(round(th,2))]['mean_all'].get('frac_merged')}"
                             for th in ENC_THRESHS)
            print(f"  K={K:>2} {line}", flush=True)
            continue
        glob = defaultdict(float); glob_n = 0
        by_mod = defaultdict(lambda: defaultdict(float))
        by_mod_n = defaultdict(int)
        by_mod_maxgrp = defaultdict(int)        # 真实最大 group 含几词 (整数 max, 非平均)
        by_mod_maxngroups = defaultdict(int)    # 单 channel 最大真近义组数 (n_multi_groups 的 max)
        g_nwith = 0                             # 有>=1个size>=2组的 channel 数
        for mod, ch_lists in parsed:
            for toks in ch_lists:
                sub = toks[:K]
                if len(sub) < 2:
                    continue
                if method == "encoder":
                    m = encoder_group_metrics(sub, enc)
                elif method == "super":
                    m = super_group_metrics(sub)
                else:
                    m = wordnet_group_metrics(sub)
                glob_n += 1; by_mod_n[mod] += 1
                by_mod_maxgrp[mod] = max(by_mod_maxgrp[mod], int(m["max_multi_size"]))
                by_mod_maxngroups[mod] = max(by_mod_maxngroups[mod], int(m["n_multi_groups"]))
                if m["n_multi_groups"] >= 1:
                    g_nwith += 1
                for key in ("frac_merged", "avg_multi_size", "frac_fragment",
                            "n_words", "n_multi_groups", "max_multi_size",
                            "n_groups_collapsed"):
                    glob[key] += m[key]; by_mod[mod][key] += m[key]

        def _avg(d, n):
            return {k: round(v / n, 4) for k, v in d.items()} if n else {}

        mean_all = _avg(glob, glob_n)
        # 口径(b): 只在'有近义组'的 channel 上平均 (分子相同, 分母换 g_nwith)
        mean_grouponly = {k: round(v / g_nwith, 4) for k, v in glob.items()} if g_nwith else {}
        per_mod = {mod: _avg(by_mod[mod], by_mod_n[mod]) for mod in by_mod}
        # best-module = frac_merged 最大的模块
        best_mod = max(per_mod, key=lambda mm: per_mod[mm].get("frac_merged", 0)) if per_mod else None
        # n_groups_collapsed: 跨模块平均 (mean_all) + max 模块值
        _gc_best = max(per_mod, key=lambda mm: per_mod[mm].get("n_groups_collapsed", 0)) if per_mod else None
        result["by_k"][str(K)] = {
            "n_channels": glob_n,
            "mean_all": mean_all,
            "mean_grouponly": mean_grouponly,
            "n_channels_with_group": g_nwith,
            "best_module": best_mod,
            "best_module_metrics": per_mod.get(best_mod, {}),
            "per_module": per_mod,
            "n_groups_collapsed_mean_all": mean_all.get("n_groups_collapsed"),
            "n_groups_collapsed_best_module": _gc_best,
            "n_groups_collapsed_best_module_value": per_mod.get(_gc_best, {}).get("n_groups_collapsed"),
            "max_group_size_int_all": max(by_mod_maxgrp.values()) if by_mod_maxgrp else 0,
            "max_group_size_int_per_module": dict(by_mod_maxgrp),
            "max_n_multi_groups_all": max(by_mod_maxngroups.values()) if by_mod_maxngroups else 0,
            "max_n_multi_groups_per_module": dict(by_mod_maxngroups),
        }
        bm = per_mod.get(best_mod, {})
        print(f"  K={K:>2}  mean_all: frac_merged={mean_all.get('frac_merged')} "
              f"avg_multi_size={mean_all.get('avg_multi_size')} "
              f"frac_frag={mean_all.get('frac_fragment')} | "
              f"best={best_mod} frac_merged={bm.get('frac_merged')}", flush=True)

    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{model}] -> {out}", flush=True)
    return result


class HFEncoder:
    """transformers 直接加载 all-MiniLM-L6-v2 + mean-pool + L2 normalize,
    提供与 sentence-transformers 同签名的 .encode(); 避开 sentence-transformers 依赖
    和被 pip 污染的 guard env (可在 miniconda3 上跑, 已含 torch/transformers)."""
    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2"):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name)
        self.model.eval()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev)

    def encode(self, sents, normalize_embeddings=True, show_progress_bar=False, batch_size=256):
        import numpy as np
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(sents), batch_size):
                b = sents[i:i + batch_size]
                enc = self.tok(b, padding=True, truncation=True, max_length=32,
                               return_tensors="pt").to(self.dev)
                h = self.model(**enc).last_hidden_state          # (B,T,H)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)   # mean-pool
                if normalize_embeddings:
                    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                out.append(emb.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, 384))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="10,20,30,50")
    ap.add_argument("--method", default="wordnet", choices=["wordnet", "encoder", "super"])
    ap.add_argument("--encoder_backend", default="hf", choices=["hf", "st"],
                    help="hf=transformers 直接加载 (默认, 无需 sentence-transformers); st=sentence-transformers")
    ap.add_argument("--no_expand", action="store_true", help="strict WordNet synset (baseline)")
    ap.add_argument("--thesaurus_table", default=None,
                    help="预构建扩充近义词查表 json; 设了就纯查表 (Leonardo 上用, 零 WordNet I/O)")
    ap.add_argument("--super_table", default=None,
                    help="super_thesaurus.json ({word: dominant lexname}); method=super 用")
    ap.add_argument("--ctx", action="store_true",
                    help="用 char-offset+句子原文把 BPE 碎片还原成完整词 (需���套 _sentence.json)")
    ap.add_argument("--limit_files", type=int, default=None)
    ap.add_argument("--limit_channels", type=int, default=None)
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    enc = None
    if a.method == "encoder":
        if a.encoder_backend == "st":
            from sentence_transformers import SentenceTransformer
            enc = SentenceTransformer("all-MiniLM-L6-v2")
        else:
            enc = HFEncoder()
    run(Path(a.in_dir), a.model, Path(a.out), ks, a.limit_files, a.limit_channels,
        method=a.method, expand=not a.no_expand, enc=enc, thes_table=a.thesaurus_table,
        ctx=a.ctx, super_table=a.super_table)
