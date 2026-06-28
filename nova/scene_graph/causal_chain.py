"""
Causal Event Chain (CEC) Builder
Converts flat event list → directed causal DAG.
Root cause → development → consequence.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import networkx as nx


CAUSAL_PATTERNS = [
    {
        "cause":  "entity_appeared",
        "effect": "zone_violation",
        "max_gap": 5.0,
        "shared_entity": True,
        "base_conf": 0.80,
        "desc_tr": "Sahneye giren varlık kısıtlı bölgeye girdi",
    },
    {
        "cause":  "zone_violation",
        "effect": "approaching_fast",
        "max_gap": 10.0,
        "shared_entity": True,
        "base_conf": 0.72,
        "desc_tr": "Bölge ihlali hızlı yaklaşmaya zemin hazırladı",
    },
    {
        "cause":  "approaching_fast",
        "effect": "proximity_violation",
        "max_gap": 5.0,
        "shared_entity": True,
        "base_conf": 0.88,
        "desc_tr": "Hızlı yaklaşma kritik mesafe ihlaline yol açtı",
    },
    {
        "cause":  "proximity_violation",
        "effect": "collision",
        "max_gap": 3.0,
        "shared_entity": True,
        "base_conf": 0.91,
        "desc_tr": "Kritik mesafe ihlali çarpışmaya dönüştü",
    },
    {
        "cause":  "collision",
        "effect": "person_fallen",
        "max_gap": 3.0,
        "shared_entity": False,
        "base_conf": 0.89,
        "desc_tr": "Çarpışma kişinin düşmesine neden oldu",
    },
    {
        "cause":  "person_fallen",
        "effect": "person_motionless",
        "max_gap": 5.0,
        "shared_entity": True,
        "base_conf": 0.92,
        "desc_tr": "Düşen kişi hareketsiz kalmaya devam etti",
    },
    {
        "cause":  "person_motionless",
        "effect": "personnel_gathering",
        "max_gap": 30.0,
        "shared_entity": False,
        "base_conf": 0.75,
        "desc_tr": "Hareketsiz kişi çevresinde personel toplandı",
    },
    {
        "cause":  "vehicle_accelerating",
        "effect": "approaching_fast",
        "max_gap": 5.0,
        "shared_entity": True,
        "base_conf": 0.78,
        "desc_tr": "Araç hız artışı hızlı yaklaşmaya yol açtı",
    },
]


@dataclass
class CausalLink:
    cause_id:    str
    effect_id:   str
    pattern:     str
    confidence:  float
    gap_seconds: float
    desc_tr:     str


class CausalChainBuilder:

    def __init__(
        self,
        window_seconds: float = 30.0,
        min_confidence: float = 0.60,
    ):
        self.window_seconds = window_seconds
        self.min_confidence = min_confidence

    def build(self, events: list[dict]) -> dict:
        if not events:
            return self._empty()

        sorted_events = sorted(events, key=lambda e: e["timestamp_seconds"])
        links = self._find_links(sorted_events)

        G = nx.DiGraph()
        for e in sorted_events:
            G.add_node(
                e["event_id"],
                event_type=e["event_type"],
                timestamp=e["timestamp"],
                timestamp_seconds=e["timestamp_seconds"],
                description=e["description_tr"],
                severity=e["severity"],
                severity_w={"DÜŞÜK":1,"ORTA":2,"YÜKSEK":3,"KRİTİK":4}.get(e["severity"],1),
            )

        for lnk in links:
            if lnk.confidence >= self.min_confidence:
                G.add_edge(
                    lnk.cause_id, lnk.effect_id,
                    confidence=lnk.confidence,
                    gap_seconds=lnk.gap_seconds,
                    description=lnk.desc_tr,
                )

        root_causes = [
            n for n in G.nodes()
            if G.in_degree(n) == 0 and G.out_degree(n) > 0
        ]

        critical_path = self._critical_path(G)
        root_desc     = self._root_cause_desc(root_causes, G, sorted_events)
        root_conf     = self._root_conf(root_causes, links)

        return {
            "root_cause":            root_desc,
            "root_cause_confidence": round(root_conf, 3),
            "chain":    self._chain_list(G, critical_path, sorted_events),
            "graph_nodes": list(G.nodes()),
            "graph_edges": [
                {
                    "from": u,
                    "to":   v,
                    "confidence":  round(G[u][v]["confidence"], 3),
                    "description": G[u][v]["description"],
                }
                for u, v in G.edges()
            ],
        }

    # ── Internals ─────────────────────────────────────────────────────

    def _find_links(self, events: list[dict]) -> list[CausalLink]:
        links: list[CausalLink] = []
        for i, cause in enumerate(events):
            for j in range(i + 1, len(events)):
                effect = events[j]
                gap = effect["timestamp_seconds"] - cause["timestamp_seconds"]
                if gap < 0 or gap > self.window_seconds:
                    continue

                for pat in CAUSAL_PATTERNS:
                    if (
                        cause["event_type"] != pat["cause"]
                        or effect["event_type"] != pat["effect"]
                    ):
                        continue
                    if gap > pat["max_gap"]:
                        continue
                    if pat["shared_entity"]:
                        c_ents = set(cause.get("entities_involved", []))
                        e_ents = set(effect.get("entities_involved", []))
                        if not c_ents & e_ents:
                            continue

                    decay = 1.0 - (gap / (pat["max_gap"] + 1)) * 0.3
                    conf  = pat["base_conf"] * decay
                    links.append(CausalLink(
                        cause_id=cause["event_id"],
                        effect_id=effect["event_id"],
                        pattern=f"{pat['cause']}→{pat['effect']}",
                        confidence=conf,
                        gap_seconds=gap,
                        desc_tr=pat["desc_tr"],
                    ))
                    break
        return links

    def _critical_path(self, G: nx.DiGraph) -> list[str]:
        if not G.nodes():
            return []
        try:
            return nx.dag_longest_path(G, weight="severity_w")
        except nx.NetworkXError:
            return list(G.nodes())[:8]

    def _chain_list(
        self,
        G: nx.DiGraph,
        path: list[str],
        events: list[dict],
    ) -> list[str]:
        emap = {e["event_id"]: e for e in events}
        result = []
        for eid in path:
            if eid in emap:
                e = emap[eid]
                result.append(
                    f"{e['timestamp']}: {e['description_tr']} "
                    f"[{e['severity']}, güven: {e['confidence']:.2f}]"
                )
        return result

    def _root_cause_desc(
        self,
        root_causes: list[str],
        G: nx.DiGraph,
        events: list[dict],
    ) -> str:
        emap = {e["event_id"]: e for e in events}
        if not root_causes:
            high = [e for e in events if e["severity"] in ("YÜKSEK", "KRİTİK")]
            return high[0]["description_tr"] if high else (events[0]["description_tr"] if events else "Belirlenemedi")
        sw = {"DÜŞÜK":1,"ORTA":2,"YÜKSEK":3,"KRİTİK":4}
        best = max(
            root_causes,
            key=lambda r: sum(
                sw.get(emap.get(d, {}).get("severity", "DÜŞÜK"), 1)
                for d in nx.descendants(G, r)
            ),
        )
        return emap.get(best, {}).get("description_tr", "Belirlenemedi")

    def _root_conf(self, root_causes: list[str], links: list[CausalLink]) -> float:
        if not root_causes or not links:
            return 0.5
        related = [l.confidence for l in links if l.cause_id in root_causes]
        return float(sum(related) / len(related)) if related else 0.6

    def _empty(self) -> dict:
        return {
            "root_cause":            "Olay zinciri tespit edilemedi",
            "root_cause_confidence": 0.0,
            "chain":       [],
            "graph_nodes": [],
            "graph_edges": [],
        }
