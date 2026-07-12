"""
Temporal Scene Graph (TSG)
Entities + relations + time → events emerge from graph Δ.
This is the architectural centrepiece of NOVA.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import networkx as nx


# ── Data classes ──────────────────────────────────────────────────────

@dataclass
class Entity:
    entity_id:     str
    entity_class:  str
    first_seen:    float
    last_seen:     float
    current_state: str = "unknown"
    current_zone:  Optional[str] = None
    pose:          Optional[str] = None
    state_history: list = field(default_factory=list)


@dataclass
class SceneEvent:
    event_id:    str
    timestamp:   float
    event_type:  str
    entities:    list[str]
    description_tr: str
    severity:    str   # DÜŞÜK | ORTA | YÜKSEK | KRİTİK
    confidence:  float
    source:      str   # tsg_topology | tsg_state | proximity | zone | motionless | gathering
    metadata:    dict = field(default_factory=dict)


# ── Constants ────────────────────────────────────────────────────────

SEVERITY_WEIGHTS = {"DÜŞÜK": 1, "ORTA": 2, "YÜKSEK": 3, "KRİTİK": 4}

def _fmt_timestamp(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"

STATE_LABELS = {
    "person": {
        ("fallen", "supine_motionless", "prone"): "fallen",
        ("running",): "running",
    },
    "vehicle": {
        (): "stopped",   # fallback
    },
}


class TemporalSceneGraph:

    def __init__(self, safety_thresholds: Optional[dict] = None):
        self.thresholds = {
            "proximity_critical_m": 1.5,
            "proximity_warning_m": 3.0,
            "fast_approach_px_per_frame": 15.0,
            "motionless_seconds": 3.0,
            "gathering_count": 3,
            **(safety_thresholds or {}),
        }

        self.entities: dict[str, Entity] = {}
        self.graph_states: list[tuple[float, nx.DiGraph]] = []
        self.events: list[SceneEvent] = []
        self._event_counter = 0
        self._motionless_tracker: dict[str, float] = {}  # entity_id → t_start
        self._motionless_emitted: set[str] = set()        # prevent spam

    # ── Public API ────────────────────────────────────────────────────

    def update(
        self,
        fast_result: dict,
        slow_result: Optional[dict] = None,
    ) -> list[SceneEvent]:
        """Ingest one frame's perception data. Returns new events."""
        t = fast_result["timestamp"]

        # Skip screened-out frames (no entities)
        if fast_result.get("screened_out"):
            return []

        new_graph = self._build_graph(fast_result, slow_result)
        self._update_entity_registry(fast_result, t)

        new_events: list[SceneEvent] = []
        if self.graph_states:
            _, prev_graph = self.graph_states[-1]
            new_events += self._detect_events(prev_graph, new_graph, t)

        new_events += self._check_motionless(fast_result, t)
        new_events += self._check_gathering(fast_result, t)

        self.graph_states.append((t, new_graph))
        # Keep only last 50 graph states to limit memory
        if len(self.graph_states) > 50:
            self.graph_states.pop(0)

        self.events.extend(new_events)
        return new_events
    
    def get_all_events(self) -> list[dict]:
        return [self._to_dict(e) for e in self.events]

    def get_entity_summary(self) -> list[dict]:
        """
        Deterministic roster of every tracked person/vehicle/object.
        Populated purely from YOLO+tracking data — no LLM/VLM required,
        so this is always available even when the model backend is down.
        Directly covers the spec's "identify events, people, and risky
        situations" requirement at the people/entity level.
        """
        out = []
        for eid, ent in self.entities.items():
            out.append({
                "entity_id":      eid,
                "class":          ent.entity_class,
                "first_seen":     _fmt_timestamp(ent.first_seen),
                "last_seen":      _fmt_timestamp(ent.last_seen),
                "final_state":    ent.current_state,
                "final_zone":     ent.current_zone,
                "n_observations": len(ent.state_history),
            })
        # Most recently active first — usually most relevant to the operator
        out.sort(key=lambda e: e["last_seen"], reverse=True)
        return out

    def get_entity_trajectory(
        self, entity_id: str, t_start: float = 0.0, t_end: float = 1e9
    ) -> list[dict]:
        if entity_id not in self.entities:
            return []
        return [
            s for s in self.entities[entity_id].state_history
            if t_start <= s["t"] <= t_end
        ]

    def get_entities_at(self, timestamp: float) -> list[dict]:
        if not self.graph_states:
            return []
        _, g = min(self.graph_states, key=lambda x: abs(x[0] - timestamp))
        return [{"entity_id": n, **g.nodes[n]} for n in g.nodes()]

    # ── Graph construction ────────────────────────────────────────────

    def _build_graph(
        self, fast: dict, slow: Optional[dict]
    ) -> nx.DiGraph:
        G = nx.DiGraph()
        entities = fast.get("entities", [])

        slow_map: dict[str, dict] = {}
        if slow:
            for e in slow.get("entities", []):
                slow_map[e.get("id", "")] = e

        for ent in entities:
            state = self._derive_state(ent)
            attrs = {
                "class":       ent.get("class", "unknown"),
                "bbox":        ent.get("bbox"),
                "state":       state,
                "zone":        ent.get("zone"),
                "pose":        ent.get("pose"),
                "velocity":    ent.get("velocity", [0.0, 0.0]),
                "confidence":  ent.get("confidence", 1.0),
                "description": slow_map.get(ent["id"], {}).get("description"),
                "interaction": slow_map.get(ent["id"], {}).get("interaction"),
            }
            G.add_node(ent["id"], **attrs)

        # Add spatial-relationship edges
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                e1, e2 = entities[i], entities[j]
                dist = self._estimate_distance(e1, e2)
                rel  = self._classify_relation(e1, e2, dist)
                if rel:
                    rv = self._relative_velocity(e1, e2)
                    G.add_edge(
                        e1["id"], e2["id"],
                        relation=rel,
                        distance_m=dist,
                        relative_velocity=rv,
                    )
        return G

    def _derive_state(self, ent: dict) -> str:
        pose  = ent.get("pose", "") or ""
        vel   = ent.get("velocity", [0.0, 0.0])
        speed = float(np.linalg.norm(vel))
        cls   = ent.get("class", "")

        if cls == "person":
            if pose in ("fallen", "supine_motionless", "prone"):
                return "fallen"
            if pose == "running" or speed > 5:
                return "running"
            if speed < 0.5:
                return "stationary"
            return "walking"
        if cls in ("forklift", "car", "truck", "bus", "motorcycle", "vehicle"):
            if speed < 0.5:
                return "stopped"
            if speed > 10:
                return "moving_fast"
            return "moving"
        return "present"

    def _classify_relation(
        self, e1: dict, e2: dict, dist: float
    ) -> Optional[str]:
        v1 = np.array(e1.get("velocity", [0.0, 0.0]))
        v2 = np.array(e2.get("velocity", [0.0, 0.0]))
        approach = float(np.linalg.norm(v1 - v2))

        if dist < self.thresholds["proximity_critical_m"]:
            return "critically_close"
        if dist < self.thresholds["proximity_warning_m"]:
            if approach > self.thresholds["fast_approach_px_per_frame"]:
                return "approaching_fast"
            return "near"
        return None

    def _estimate_distance(self, e1: dict, e2: dict) -> float:
        b1, b2 = e1.get("bbox"), e2.get("bbox")
        if not b1 or not b2:
            return 100.0
        c1 = np.array([(b1[0] + b1[2]) / 2, b1[3]])
        c2 = np.array([(b2[0] + b2[2]) / 2, b2[3]])
        h1 = max(b1[3] - b1[1], 1)
        scale = 1.7 / h1  # assume 1.7m person height for scale
        return float(np.linalg.norm(c1 - c2) * scale)

    def _relative_velocity(self, e1: dict, e2: dict) -> float:
        v1 = np.array(e1.get("velocity", [0.0, 0.0]))
        v2 = np.array(e2.get("velocity", [0.0, 0.0]))
        return float(np.linalg.norm(v1 - v2))

    # ── Event detection ───────────────────────────────────────────────

    def _detect_events(
        self,
        G_prev: nx.DiGraph,
        G_curr: nx.DiGraph,
        t: float,
    ) -> list[SceneEvent]:
        events: list[SceneEvent] = []

        prev_edges = {(u, v): d for u, v, d in G_prev.edges(data=True)}
        curr_edges = {(u, v): d for u, v, d in G_curr.edges(data=True)}

        # New edges
        for (u, v), data in curr_edges.items():
            rel = data.get("relation")
            prev_d = prev_edges.get((u, v), {}).get("distance_m", 100.0)
            curr_d = data.get("distance_m", 100.0)

            if (u, v) not in prev_edges:
                if rel == "critically_close":
                    events.append(self._make(
                        t, "proximity_violation", [u, v],
                        f"{u} ve {v} kritik yakınlık sınırını aştı ({curr_d:.1f}m)",
                        "KRİTİK", 0.90,
                        {"distance_m": curr_d, "relation": rel},
                    ))
                elif rel == "approaching_fast":
                    events.append(self._make(
                        t, "approaching_fast", [u, v],
                        f"{u} yüksek hızda {v}'a yaklaşıyor",
                        "YÜKSEK", 0.85,
                        {"relative_velocity": data.get("relative_velocity")},
                    ))
            else:
                # Existing edge — check collision threshold
                if curr_d < 0.3 and prev_d >= 0.3:
                    events.append(self._make(
                        t, "collision", [u, v],
                        f"ÇARPIŞMA: {u} ile {v} arasında fiziksel temas",
                        "KRİTİK", 0.93,
                        {"distance_m": curr_d},
                    ))

        # Node state changes
        for node in G_curr.nodes():
            if node not in G_prev.nodes():
                cls = G_curr.nodes[node].get("class", "nesne")
                events.append(self._make(
                    t, "entity_appeared", [node],
                    f"Sahneye yeni {cls} girdi: {node}",
                    "DÜŞÜK", 0.82, {"class": cls},
                ))
                continue

            prev_state = G_prev.nodes[node].get("state")
            curr_state = G_curr.nodes[node].get("state")
            if prev_state != curr_state:
                if curr_state == "fallen":
                    events.append(self._make(
                        t, "person_fallen", [node],
                        f"{node} yere düştü / hareketsiz konumda",
                        "KRİTİK", 0.88,
                        {"prev_state": prev_state,
                         "pose": G_curr.nodes[node].get("pose")},
                    ))
                elif curr_state == "running" and prev_state != "running":
                    events.append(self._make(
                        t, "person_running", [node],
                        f"{node} koşmaya başladı",
                        "ORTA", 0.80, {},
                    ))
                elif curr_state in ("moving_fast",) and prev_state in ("stopped", "moving"):
                    events.append(self._make(
                        t, "vehicle_accelerating", [node],
                        f"{node} hız artırdı",
                        "ORTA", 0.75, {},
                    ))

            # Zone change
            prev_zone = G_prev.nodes[node].get("zone")
            curr_zone = G_curr.nodes[node].get("zone")
            if curr_zone and curr_zone != prev_zone:
                if "restricted" in str(curr_zone).lower():
                    events.append(self._make(
                        t, "zone_violation", [node],
                        f"{node} kısıtlı bölgeye girdi: {curr_zone}",
                        "YÜKSEK", 0.87, {"zone": curr_zone},
                    ))

        return events

    def _check_motionless(
        self, fast: dict, t: float
    ) -> list[SceneEvent]:
        events: list[SceneEvent] = []
        threshold = self.thresholds["motionless_seconds"]

        for ent in fast.get("entities", []):
            eid   = ent["id"]
            speed = float(np.linalg.norm(ent.get("velocity", [0.0, 0.0])))
            pose  = ent.get("pose", "") or ""

            if speed < 0.5 and pose in ("fallen", "supine_motionless", "prone"):
                if eid not in self._motionless_tracker:
                    self._motionless_tracker[eid] = t
                else:
                    duration = t - self._motionless_tracker[eid]
                    # Emit every 10s after threshold
                    tick = int(duration / 10)
                    key  = f"{eid}_{tick}"
                    if duration >= threshold and key not in self._motionless_emitted:
                        self._motionless_emitted.add(key)
                        events.append(self._make(
                            t, "person_motionless", [eid],
                            f"{eid} {duration:.0f} saniyedir hareketsiz yatıyor",
                            "KRİTİK", 0.91,
                            {"duration_seconds": round(duration, 1), "pose": pose},
                        ))
            else:
                self._motionless_tracker.pop(eid, None)

        return events

    def _check_gathering(
        self, fast: dict, t: float
    ) -> list[SceneEvent]:
        persons = [e for e in fast.get("entities", []) if e.get("class") == "person"]
        if len(persons) < self.thresholds["gathering_count"]:
            return []

        centers = []
        for p in persons:
            b = p.get("bbox")
            if b:
                centers.append(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]))

        if len(centers) < self.thresholds["gathering_count"]:
            return []

        centroid = np.mean(centers, axis=0)
        spread   = float(np.mean([np.linalg.norm(c - centroid) for c in centers]))

        if spread < 120:  # tight cluster in pixel space
            return [self._make(
                t, "personnel_gathering",
                [p["id"] for p in persons],
                f"{len(persons)} kişi dar bir alanda toplandı",
                "ORTA", 0.78,
                {"count": len(persons), "spread_px": round(spread, 1)},
            )]
        return []

    # ── Entity registry ───────────────────────────────────────────────

    def _update_entity_registry(self, fast: dict, t: float):
        for ent in fast.get("entities", []):
            eid   = ent["id"]
            state = self._derive_state(ent)

            if eid not in self.entities:
                self.entities[eid] = Entity(
                    entity_id=eid,
                    entity_class=ent.get("class", "unknown"),
                    first_seen=t,
                    last_seen=t,
                    current_state=state,
                    current_zone=ent.get("zone"),
                    pose=ent.get("pose"),
                )
            else:
                self.entities[eid].last_seen     = t
                self.entities[eid].current_state = state
                self.entities[eid].current_zone  = ent.get("zone")
                self.entities[eid].pose          = ent.get("pose")

            self.entities[eid].state_history.append({
                "t":        t,
                "state":    state,
                "bbox":     ent.get("bbox"),
                "zone":     ent.get("zone"),
                "pose":     ent.get("pose"),
                "velocity": ent.get("velocity"),
            })

    # ── Helpers ───────────────────────────────────────────────────────

    def _make(
        self,
        t: float,
        event_type: str,
        entities: list[str],
        description_tr: str,
        severity: str,
        confidence: float,
        metadata: dict,
    ) -> SceneEvent:
        self._event_counter += 1
        return SceneEvent(
            event_id=f"evt_{self._event_counter:04d}",
            timestamp=t,
            event_type=event_type,
            entities=entities,
            description_tr=description_tr,
            severity=severity,
            confidence=confidence,
            source="tsg",
            metadata=metadata,
        )

    def _to_dict(self, e: SceneEvent) -> dict:
        return {
            "event_id":          e.event_id,
            "timestamp":         _fmt_timestamp(e.timestamp),
            "timestamp_seconds": e.timestamp,
            "event_type":        e.event_type,
            "entities_involved": e.entities,
            "description_tr":    e.description_tr,
            "severity":          e.severity,
            "confidence":        round(e.confidence, 3),
            "source":            e.source,
            "metadata":          e.metadata,
        }
