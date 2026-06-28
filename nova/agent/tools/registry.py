"""
Agent Tool Implementations
Each tool is a callable: (context: dict, **params) -> Any
"""
from __future__ import annotations
import json
import re
from typing import Any


def get_event_list(context: dict, **_) -> dict:
    """Return all detected events and the causal chain."""
    return {
        "events":         context.get("events", []),
        "causal_chain":   context.get("causal_chain", {}),
        "n_events":       len(context.get("events", [])),
        "critical_count": sum(
            1 for e in context.get("events", [])
            if e.get("severity") in ("KRİTİK", "YÜKSEK")
        ),
    }


def make_analyze_frame(slow_track):
    def analyze_frame(context: dict, timestamp: float, **_) -> dict:
        keyframes = context.get("keyframes", [])
        if not keyframes:
            return {"error": "Anahtar kare bulunamadı"}
        closest = min(keyframes, key=lambda kf: abs(kf["timestamp"] - timestamp))
        fast_ctx = next(
            (f for f in context.get("fast_results", [])
             if abs(f["timestamp"] - closest["timestamp"]) < 0.5),
            None,
        )
        result = slow_track.process(closest["frame"], closest["timestamp"], fast_ctx)
        return {
            "actual_timestamp": closest["timestamp"],
            "scene_context":    result.get("scene_context"),
            "hazards":          result.get("hazards", []),
            "interactions":     result.get("interactions", []),
            "is_anomalous":     result.get("is_anomalous", False),
        }
    return analyze_frame


def make_zoom_region(slow_track):
    def zoom_region(context: dict, timestamp: float, bbox: list,
                    question: str = "Bu bölgede tehlikeli bir durum var mı?", **_) -> dict:
        keyframes = context.get("keyframes", [])
        if not keyframes:
            return {"error": "Anahtar kare bulunamadı"}
        closest = min(keyframes, key=lambda kf: abs(kf["timestamp"] - timestamp))
        return slow_track.analyze_region(closest["frame"], bbox, closest["timestamp"], question)
    return zoom_region


def make_check_entity_pose(fast_track):
    def check_entity_pose(context: dict, timestamp: float, **_) -> list[dict]:
        fast_results = context.get("fast_results", [])
        if not fast_results:
            return []
        closest = min(fast_results, key=lambda r: abs(r["timestamp"] - timestamp))
        return [
            {"entity_id": e["id"], "class": e["class"],
             "pose": e.get("pose", "unknown"),
             "confidence": e.get("confidence", 0.0), "zone": e.get("zone")}
            for e in closest.get("entities", []) if e["class"] == "person"
        ]
    return check_entity_pose


def make_track_entity(tsg):
    def track_entity(context: dict, entity_id: str,
                     t_start: float = 0.0, t_end: float = 1e9, **_) -> dict:
        trajectory = tsg.get_entity_trajectory(entity_id, t_start, t_end)
        if not trajectory:
            return {"error": f"Varlık bulunamadı: {entity_id}",
                    "available_ids": list(tsg.entities.keys())[:20]}
        entity = tsg.entities.get(entity_id)
        return {"entity_id": entity_id,
                "class": entity.entity_class if entity else "unknown",
                "first_seen": entity.first_seen if entity else None,
                "last_seen": entity.last_seen if entity else None,
                "trajectory": trajectory, "n_states": len(trajectory)}
    return track_entity


def make_retrieve_scenario(rari):
    def retrieve_scenario(context: dict, description: str, top_k: int = 3, **_) -> list[dict]:
        try:
            results = rari.retrieve(description, top_k=top_k)
            return [
                {"scenario": r["description"], "type": r["type"],
                 "risk_level": r["risk_level"],
                 "immediate_actions": r["standard_protocol"]["immediate_actions"],
                 "contraindications": r["standard_protocol"].get("contraindications", []),
                 "outcome_distribution": r.get("outcome_distribution", {}),
                 "relevance_score": round(r.get("relevance_score", 0.0), 3)}
                for r in results
            ]
        except Exception as exc:
            return [{"error": str(exc)}]
    return retrieve_scenario


def make_project_risk(llm_client, model_id: str):
    def project_risk(context: dict, situation: str, duration_minutes: int = 10, **_) -> dict:
        prompt = f"""Mevcut operasyonel durum {duration_minutes} dakika devam ederse ne olur?

DURUM: {situation}

SADECE JSON yanıt ver:
{{
  "projections": [
    {{"scenario": "...", "probability": 0.XX, "timeframe": "X-Y dakika", "severity": "KRİTİK"}}
  ],
  "recommended_window": "acil müdahale için önerilen süre"
}}"""
        try:
            resp = llm_client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400, temperature=0.3,
            )
            raw   = resp.choices[0].message.content
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return json.loads(match.group())
            return {"projections": [], "raw": raw}
        except Exception as exc:
            return {"error": str(exc), "projections": []}
    return project_risk


def build_tool_registry(slow_track, fast_track, tsg, rari, llm_client, model_id: str) -> dict:
    return {
        "get_event_list":    get_event_list,
        "analyze_frame":     make_analyze_frame(slow_track),
        "zoom_region":       make_zoom_region(slow_track),
        "check_entity_pose": make_check_entity_pose(fast_track),
        "track_entity":      make_track_entity(tsg),
        "retrieve_scenario": make_retrieve_scenario(rari),
        "project_risk":      make_project_risk(llm_client, model_id),
    }
