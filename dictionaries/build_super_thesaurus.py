#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 WordNet-super (同类别) 查表: {word: [lexnames]}.
lexname = WordNet 词汇类别 (45 类: noun.person/noun.animal/noun.food/verb.motion/...).
两��共享任一 lexname => 同'类别'组 (人名/动物/食物/职业/情感/动作... 各自成类).
比近义(synset)宽: 近义两词必共享 lexname, 故 super 是近义的超集.
输出 super_thesaurus.json. 本地 FS 快, 全量 ~分钟级.
"""
import json, time
from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer

LEMM = WordNetLemmatizer()
POS = ["n", "v", "a", "r"]

def lemma_forms(t):
    forms = {t}
    for p in POS:
        try: forms.add(LEMM.lemmatize(t, p))
        except Exception: pass
    return forms

def dominant_lexname(t):
    """该词的主导词汇类别 = 其自身(或还原形) 第一个 synset 的 lexname.
    用主导(非全部) 避免多义词撑爆: dog->noun.animal, einstein->noun.person, pizza->noun.food.
    全部 lexname 会让 run(16类)/dog(5类) 几乎和所有词同类 -> frac 退化为 1."""
    for f in [t] + [x for x in lemma_forms(t) if x != t]:
        ss = wn.synsets(f)
        if ss:
            return ss[0].lexname()
    return None

def main():
    t0 = time.time()
    vocab = set()
    for s in wn.all_synsets():
        for l in s.lemmas():
            w = l.name().lower().replace("_", " ")
            if w.isalpha() and len(w) >= 2:
                vocab.add(w)
    print(f"vocab from wordnet lemmas: {len(vocab)}  ({time.time()-t0:.0f}s)", flush=True)
    table = {}
    for i, w in enumerate(sorted(vocab)):
        d = dominant_lexname(w)
        if d:
            table[w] = d
        if i % 20000 == 0:
            print(f"  {i}/{len(vocab)} ({time.time()-t0:.0f}s)", flush=True)
    out = "super_thesaurus.json"
    json.dump(table, open(out, "w", encoding="utf-8"))
    print(f"wrote {len(table)} entries -> {out} ({time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
