# -*- coding: utf-8 -*-
"""Retrieve evidence using dense, lexical and topology-assisted ranking."""

import argparse
import collections
import csv
import json
import math
import os
import re

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORP = os.path.join(BASE, "01_corpus")
EVID = os.path.join(BASE, "03_evidence")
QUER = os.path.join(BASE, "04_queries")
KGDIR = os.path.join(BASE, "02_kg")
OUT = os.path.join(BASE, "05_results")

RRF_K = 60
GRAPH_TAU = 0.75
TOP_K = 5                 # 部署系统 retrieve(top_k=5)
CHUNK_CHAR_CAP = 1200     # 注入上下文时的单块截断长度（防止单块 9600 字挤爆提示词）

CONDITIONS = ["P0_no_retrieval", "P1_dense", "P2_bm25",
              "P3_rrf", "P4_rrf_kg", "P5_rrf_kg_validator"]
RETRIEVAL_OF = {
    "P0_no_retrieval": None,
    "P1_dense": "dense",
    "P2_bm25": "bm25",
    "P3_rrf": "rrf",
    "P4_rrf_kg": "rrf_kg",
    "P5_rrf_kg_validator": "rrf_kg",
}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_index(corpus_cond="flat"):
    """与 13_retrieval_eval.load_index 完全一致（flat = 文献块 + 证据卡）。"""
    items = []
    for c in read_csv(os.path.join(CORP, "curated_chunks.csv")):
        items.append({"id": c["chunk_id"], "text": c["text"], "kind": "lit",
                      "doc_id": c["doc_id"], "title": c["title"],
                      "topic": c["topic"], "source": c.get("source", ""),
                      "entities": ""})
    cards = read_csv(os.path.join(EVID, "cards_base.csv"))
    if corpus_cond == "doc":
        cards = cards + read_csv(os.path.join(EVID, "cards_with_topology.csv"))
    seen, uniq = set(), []
    for c in cards:
        if c["card_id"] in seen:
            continue
        seen.add(c["card_id"])
        uniq.append(c)
    for c in uniq:
        items.append({"id": c["card_id"], "text": c["title"] + "。" + c["text"],
                      "kind": "card", "doc_id": c["card_id"], "title": c["title"],
                      "topic": c["card_type"], "source": c.get("source", ""),
                      "entities": c["entities"]})
    return items


def path_coords(nodes, edges):
    """工艺路径坐标：与 13 相同（单目标投加点 = 单元进口，多目标 = 单元界面）。"""
    children = collections.defaultdict(list)
    for e in edges:
        if e["relation"] == "flows_to":
            children[e["src"]].append(e["dst"])
    coord = {"PU_RAW": 0.0}
    frontier = ["PU_RAW"]
    while frontier:
        nxt = []
        for u in frontier:
            for v in children[u]:
                c = coord[u] + 1.0
                if v not in coord or coord[v] < c:
                    coord[v] = c
                    nxt.append(v)
        frontier = nxt
    for n in nodes.values():
        nid, ntype = n["node_id"], n["type"]
        if nid in coord:
            continue
        if ntype == "dosing_point":
            tg = [e["dst"] for e in edges
                  if e["relation"] == "injects_into" and e["src"] == nid]
            c = [coord[t] for t in tg if t in coord]
            if c:
                coord[nid] = (min(c) + 0.5) if len(c) >= 2 else (min(c) - 0.5)
        elif ntype == "instrument" and n.get("measures", "") in coord:
            coord[nid] = coord[n["measures"]]
        elif ntype == "target_channel" and n.get("actuates", "") in coord:
            coord[nid] = coord[n["actuates"]]
    return coord


_tok = None


def tokenize(text):
    global _tok
    if _tok is None:
        import jieba
        jieba.setLogLevel(60)
        _tok = jieba
    t = text.lower()
    out = []
    for p in re.split(r"[^0-9a-z\u4e00-\u9fff%#\.]+", t):
        if not p:
            continue
        if re.search(r"[\u4e00-\u9fff]", p):
            out.extend([w for w in _tok.lcut(p) if w.strip()])
        else:
            out.append(p)
    return out


class Retriever:
    """六条件检索器。P0/P1/P2/P3/P4 共用一份索引，构造一次即可。"""

    def __init__(self, corpus_cond="flat", emb_model=None, emb_cache=None):
        self.corpus_cond = corpus_cond
        self.items = load_index(corpus_cond)
        self.item_by_id = {it["id"]: it for it in self.items}
        self.nodes, self.edges = self._load_graph()
        self.coord = path_coords(self.nodes, self.edges)
        self._prepare_entities()

        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(it["text"]) for it in self.items])

        from sentence_transformers import SentenceTransformer
        model_name = emb_model or \
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.model = SentenceTransformer(model_name, device="cpu")
        cache = emb_cache or os.path.join(OUT, "emb_cache_%s.npy" % corpus_cond)
        if os.path.exists(cache):
            self.item_vecs = np.load(cache)
            if self.item_vecs.shape[0] != len(self.items):
                raise RuntimeError("嵌入缓存与语料条目数不一致：%d vs %d"
                                   % (self.item_vecs.shape[0], len(self.items)))
        else:
            self.item_vecs = self.model.encode(
                [it["text"] for it in self.items], batch_size=32,
                show_progress_bar=False, normalize_embeddings=True)
            np.save(cache, self.item_vecs)

    # ---------- 图谱 ----------
    def _load_graph(self):
        nodes = {r["node_id"]: r for r in read_csv(os.path.join(KGDIR, "kg_nodes.csv"))}
        edges = read_csv(os.path.join(KGDIR, "kg_edges.csv"))
        return nodes, edges

    def _prepare_entities(self):
        alias_list = []
        for n in self.nodes.values():
            for a in (n.get("aliases") or "").split("|"):
                a = a.strip()
                if not a:
                    continue
                cjk = bool(re.search(r"[\u4e00-\u9fff]", a))
                if len(a) >= (3 if cjk else 5):
                    alias_list.append((a.lower(), n["node_id"]))
        alias_list.sort(key=lambda x: -len(x[0]))
        self.alias_list = alias_list
        for it in self.items:
            ents = [e for e in (it["entities"].split("|") if it["entities"] else []) if e]
            if not ents:
                ents = self.link(it["text"])
            it["ents"] = set(e for e in ents if e in self.nodes)

    def link(self, text):
        tl = text.lower()
        return list(dict.fromkeys(nid for a, nid in self.alias_list if a in tl))

    UNIT_TERMS = [
        ("PU_RAW", ["原水", "进水", "取水", "raw water", "influent", "intake"]),
        ("PU_MIX", ["混合池", "混合", "mixing", "rapid mix"]),
        ("PU_FLOCC", ["絮凝池", "絮凝", "flocculat"]),
        ("PU_SED1", ["沉淀池", "沉淀", "sediment", "clarif"]),
        ("PU_FILT", ["滤池", "过滤", "filter", "filtrat"]),
        ("PU_CW", ["清水池", "clearwell", "clear well"]),
        ("PU_OUT", ["出厂", "总管", "finished water", "plant outlet"]),
    ]
    TYPE_TERMS = [
        ("chlorine", ["加氯", "氯", "chlorin", "chlorine"]),
        ("alum", ["加矾", "投矾", "矾", "alum", "coagulant"]),
    ]
    AFTER_CUES = ["之后", "以后", "后", "下游", "后面", "after", "downstream", "post-"]
    BEFORE_CUES = ["之前", "以前", "前", "上游", "前面", "before", "upstream", "pre-"]

    def resolve_by_position(self, text):
        """把「沉淀之后 / 过滤之前 / after sedimentation」解算到具体工艺实体。"""
        tl = text.lower()
        constraints = []
        for uid, terms in self.UNIT_TERMS:
            if uid not in self.coord:
                continue
            hit = None
            for t in terms:
                for m in re.finditer(re.escape(t), tl):
                    tail = tl[m.end():m.end() + 3]
                    head = tl[max(0, m.start() - 14):m.start()]
                    rel = None
                    if re.match(r"^(之后|以后|后|下游|后面)", tail):
                        rel = "+"
                    elif re.match(r"^(之前|以前|前|上游|前面)", tail):
                        rel = "-"
                    elif re.search(r"(after|downstream of)\s*$", head):
                        rel = "+"
                    elif re.search(r"(before|upstream of)\s*$", head):
                        rel = "-"
                    elif re.match(r"^post-", t) and tail:
                        rel = "+"
                    if rel:
                        hit = (rel, self.coord[uid])
                        break
                if hit:
                    break
            if hit:
                constraints.append(hit)
        if not constraints:
            return []
        kinds = set()
        for kind, terms in self.TYPE_TERMS:
            if any(t in tl for t in terms):
                kinds.add(kind)
        out = []
        for n in self.nodes.values():
            nid, ntype = n["node_id"], n["type"]
            if ntype not in ("dosing_point", "instrument", "target_channel"):
                continue
            if nid not in self.coord:
                continue
            c = self.coord[nid]
            ok = True
            for rel, cu in constraints:
                if rel == "+" and not (c > cu + 0.01):
                    ok = False
                if rel == "-" and not (c < cu - 0.01):
                    ok = False
            if not ok:
                continue
            if kinds:
                low = (nid + " " + (n.get("aliases") or "") + " " +
                       (n.get("label_en") or "")).lower()
                if not any((k == "chlorine" and ("cl" in nid.lower() or "chlorin" in low))
                           or (k == "alum" and ("alum" in nid.lower() or "alum" in low))
                           for k in kinds):
                    continue
            out.append(nid)
        return out

    def qentities(self, text):
        return set(self.link(text)) | set(self.resolve_by_position(text))

    def gscore(self, qents, cents):
        qc = [self.coord[e] for e in qents if e in self.coord]
        cc = [self.coord[e] for e in cents if e in self.coord]
        if not qc or not cc:
            return None
        return math.exp(-min(abs(a - b) for a in qc for b in cc) / GRAPH_TAU)

    def kg_context(self, query):
        """部署模板里的【全局空间与工艺拓扑图谱】段（按 R4 的实体解算增强）。"""
        lines = []
        for nid in sorted(self.qentities(query)):
            n = self.nodes.get(nid)
            if not n:
                continue
            pred = [e["src"] for e in self.edges
                    if e["relation"] == "flows_to" and e["dst"] == nid]
            succ = [e["dst"] for e in self.edges
                    if e["relation"] == "flows_to" and e["src"] == nid]
            inj = [e["dst"] for e in self.edges
                   if e["relation"] == "injects_into" and e["src"] == nid]
            meas = [e["dst"] for e in self.edges
                    if e["relation"] == "measures" and e["src"] == nid]
            label = n.get("label_zh") or n.get("label_en") or nid
            parts = []
            if pred:
                parts.append("上游单元 %s" % "、".join(pred))
            if succ:
                parts.append("下游单元 %s" % "、".join(succ))
            if inj:
                parts.append("注入位置 %s" % "、".join(inj))
            if meas:
                parts.append("监测对象 %s" % "、".join(meas))
            if parts:
                lines.append("【工艺拓扑诊断】：[%s]（%s）%s。"
                             % (nid, label, "；".join(parts)))
        return "\n".join(lines)

    # ---------- 检索 ----------
    def _rank(self, query):
        rb = np.argsort(-self.bm25.get_scores(tokenize(query)))
        qvec = self.model.encode([query], normalize_embeddings=True)[0]
        dsc = self.item_vecs @ qvec
        rd = np.argsort(-dsc)
        qents = self.qentities(query)
        graph_active = len(qents) > 0 and any(e in self.coord for e in qents)
        if graph_active:
            g_all = np.array([
                -1.0 if (not self.items[i]["ents"] or self.gscore(qents, self.items[i]["ents"]) is None)
                else float(self.gscore(qents, self.items[i]["ents"]))
                for i in range(len(self.items))])
        else:
            g_all = np.full(len(self.items), -1.0)
        rg = np.argsort(-g_all)

        def rrf(rank_lists):
            agg = collections.defaultdict(float)
            for rl in rank_lists:
                for pos, idx in enumerate(rl):
                    agg[idx] += 1.0 / (RRF_K + pos + 1)
            return sorted(agg.items(), key=lambda kv: -kv[1])

        f2 = [i for i, _ in rrf([rb, rd])]
        f3 = [i for i, _ in rrf([rb, rd, rg] if graph_active else [rb, rd])]
        return {"dense": [self.items[i]["id"] for i in rd],
                "bm25": [self.items[i]["id"] for i in rb],
                "rrf": [self.items[i]["id"] for i in f2],
                "rrf_kg": [self.items[i]["id"] for i in f3],
                "graph_active": graph_active,
                "qents": sorted(qents),
                "top1_dense": float(dsc[rd[0]])}

    def retrieve(self, query, condition, top_k=TOP_K):
        """按条件返回命中条目（含来源标签与截断后的正文）。"""
        variant = RETRIEVAL_OF[condition]
        rec = {"condition": condition, "variant": variant, "hits": [],
               "graph_active": False, "qents": [], "kg_context": ""}
        if variant is None:
            return rec
        rk = self._rank(query)
        rec["graph_active"] = rk["graph_active"]
        rec["qents"] = rk["qents"]
        ids = rk[variant][:top_k]
        for rank, iid in enumerate(ids):
            it = self.item_by_id[iid]
            text = it["text"]
            if len(text) > CHUNK_CHAR_CAP:
                text = text[:CHUNK_CHAR_CAP] + "……"
            rec["hits"].append({"rank": rank + 1, "item_id": iid, "kind": it["kind"],
                                "doc_id": it["doc_id"], "title": it["title"],
                                "topic": it["topic"], "text": text})
        if condition in ("P4_rrf_kg", "P5_rrf_kg_validator"):
            rec["kg_context"] = self.kg_context(query)
        return rec


def context_block(rec, include_topology=False):
    """按部署模板的格式拼装知识库上下文（与 water_logic.py L897-900 同构）。"""
    parts = []
    for h in rec.get("hits", []):
        parts.append("【来源: %s | 工艺段: %s】\n%s" % (h["title"], h["topic"], h["text"]))
    return "\n\n---\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="flat", choices=["flat", "doc"])
    ap.add_argument("--limit", type=int, default=0, help="调试用：只跑前 N 条查询")
    args = ap.parse_args()

    queries = read_csv(os.path.join(QUER, "queries.csv"))
    if args.limit:
        queries = queries[:args.limit]
    rt = Retriever(args.corpus)
    print("语料条件 %s：%d 块（文献 %d / 证据卡 %d）"
          % (args.corpus, len(rt.items),
             sum(1 for i in rt.items if i["kind"] == "lit"),
             sum(1 for i in rt.items if i["kind"] == "card")))

    out_path = os.path.join(OUT, "retrieval_cache_%s.jsonl" % args.corpus)
    n_graph_active = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for q in queries:
            for cond in CONDITIONS:
                rec = rt.retrieve(q["query_zh"], cond)
                rec["qid"] = q["qid"]
                rec["category"] = q["category"]
                rec["query"] = q["query_zh"]
                if rec["graph_active"]:
                    n_graph_active += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("写入 %s（%d 条记录，图谱激活 %d 次）"
          % (out_path, len(queries) * len(CONDITIONS), n_graph_active))

    # 抽查：确认各条件的 top-1 确实不同
    print("\n抽查前 3 条查询的各条件 top-1：")
    for q in queries[:3]:
        print("  [%s] %s" % (q["qid"], q["query_zh"][:40]))
        for cond in CONDITIONS:
            rec = rt.retrieve(q["query_zh"], cond)
            top = rec["hits"][0]["doc_id"] if rec["hits"] else "（无）"
            print("      %-22s %s" % (cond, top))


if __name__ == "__main__":
    main()
