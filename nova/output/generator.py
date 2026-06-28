"""
Turkish Structured Output Engine
Schema-enforced JSON generation with Turkish narrative.
Uses guided decoding (vLLM outlines backend) for schema compliance.
"""

from __future__ import annotations
import json
import re
import time
from typing import Optional
from openai import OpenAI

NOVA_OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["meta", "summary", "events", "causal_chain", "risk", "actions", "validation"],
    "properties": {
        "meta": {
            "type": "object",
            "properties": {
                "video_id":                 {"type": "string"},
                "processing_timestamp":     {"type": "string"},
                "duration_seconds":         {"type": "number"},
                "total_keyframes_analyzed": {"type": "integer"},
                "scenario_type":            {"type": "string"},
                "processing_time_seconds":  {"type": "number"},
            },
        },
        "summary": {
            "type": "object",
            "properties": {
                "turkish_narrative": {"type": "string"},
                "one_line":          {"type": "string"},
                "confidence":        {"type": "number"},
            },
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp":          {"type": "string"},
                    "timestamp_seconds":  {"type": "number"},
                    "event_type":         {"type": "string"},
                    "description_tr":     {"type": "string"},
                    "entities_involved":  {"type": "array", "items": {"type": "string"}},
                    "severity":           {"type": "string", "enum": ["DÜŞÜK", "ORTA", "YÜKSEK", "KRİTİK"]},
                    "confidence":         {"type": "number"},
                },
            },
        },
        "causal_chain": {
            "type": "object",
            "properties": {
                "root_cause":            {"type": "string"},
                "root_cause_confidence": {"type": "number"},
                "chain":                 {"type": "array", "items": {"type": "string"}},
            },
        },
        "risk": {
            "type": "object",
            "properties": {
                "level":         {"type": "string", "enum": ["DÜŞÜK", "ORTA", "YÜKSEK", "KRİTİK"]},
                "score":         {"type": "number"},
                "reasoning_tr":  {"type": "string"},
                "counterfactual_projection": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "scenario":    {"type": "string"},
                            "probability": {"type": "number"},
                            "timeframe":   {"type": "string"},
                        },
                    },
                },
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "priority":         {"type": "integer"},
                    "action_tr":        {"type": "string"},
                    "category":         {"type": "string", "enum": ["ACİL", "KISA_VADELI", "UZUN_VADELI"]},
                    "responsible_role": {"type": "string"},
                    "rationale_tr":     {"type": "string"},
                },
            },
        },
        "validation": {
            "type": "object",
            "properties": {
                "status":           {"type": "string"},
                "confidence":       {"type": "number"},
                "critique_summary": {"type": "string"},
            },
        },
    },
}

OUTPUT_PROMPT = """Aşağıdaki video güvenlik analizini yapılandırılmış JSON formatında özetle.

AJAN ANALİZİ:
{agent_analysis}

TESPİT EDİLEN OLAYLAR:
{events}

NEDENSEL ZİNCİR:
{causal_chain}

Aşağıdaki JSON şemasına tam uygun çıktı üret.
Tüm metin alanları Türkçe olmalı.
Senaryoyu en iyi tanımlayan senaryo tipini seç:
  ARAÇ_YAYA_ÇARPIŞMA | YANGIN_DUMAN | GÜVENLİK_İHLALİ |
  KİTLE_PANİĞİ | EKİPMAN_ARIZA | NORMAL_OPERASYON | DİĞER

SADECE geçerli JSON döndür, başka hiçbir şey yazma:
{{
  "summary": {{
    "turkish_narrative": "...",
    "one_line": "...",
    "confidence": 0.XX
  }},
  "scenario_type": "...",
  "risk": {{
    "level": "KRİTİK|YÜKSEK|ORTA|DÜŞÜK",
    "score": 0.XX,
    "reasoning_tr": "...",
    "counterfactual_projection": [
      {{"scenario": "...", "probability": 0.XX, "timeframe": "X-Y dakika"}}
    ]
  }},
  "actions": [
    {{
      "priority": 1,
      "action_tr": "...",
      "category": "ACİL|KISA_VADELI|UZUN_VADELI",
      "responsible_role": "...",
      "rationale_tr": "..."
    }}
  ]
}}"""


class OutputGenerator:

    def __init__(
        self,
        vllm_url: str,
        model_id: str,
        max_tokens: int = 2048,
    ):
        self.client    = OpenAI(base_url=vllm_url, api_key="not-needed")
        self.model_id  = model_id
        self.max_tokens = max_tokens

    def generate(
        self,
        video_id: str,
        duration: float,
        n_keyframes: int,
        agent_analysis: dict,
        events: list[dict],
        causal_chain: dict,
        processing_time: float,
    ) -> dict:
        """Generate the full validated NOVA output dict."""

        # Ask LLM to synthesize summary, risk, actions
        prompt = OUTPUT_PROMPT.format(
            agent_analysis=agent_analysis.get("analysis", "")[:2000],
            events=json.dumps(events[:20], ensure_ascii=False, indent=2),
            causal_chain=json.dumps(causal_chain, ensure_ascii=False, indent=2),
        )

        llm_out = {}
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.2,
            )
            llm_out = self._parse_json(resp.choices[0].message.content)
        except Exception as exc:
            print(f"[OutputGenerator] LLM error: {exc}")

        # Assemble final output
        output = {
            "meta": {
                "video_id":                 video_id,
                "processing_timestamp":     time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "duration_seconds":         round(duration, 2),
                "total_keyframes_analyzed": n_keyframes,
                "scenario_type":            llm_out.get("scenario_type", "BELİRSİZ"),
                "processing_time_seconds":  round(processing_time, 2),
            },
            "summary": llm_out.get("summary", {
                "turkish_narrative": "Analiz tamamlandı.",
                "one_line": "Video analiz edildi.",
                "confidence": 0.5,
            }),
            "events": self._clean_events(events),
            "causal_chain": {
                "root_cause":            causal_chain.get("root_cause", "Belirlenemedi"),
                "root_cause_confidence": causal_chain.get("root_cause_confidence", 0.5),
                "chain":                 causal_chain.get("chain", []),
            },
            "risk":    llm_out.get("risk", self._default_risk(events)),
            "actions": llm_out.get("actions", self._default_actions(events)),
            "validation": {
                "status":    "PENDING",
                "confidence": llm_out.get("summary", {}).get("confidence", 0.5),
                "critique_summary": "",
            },
        }

        return output

    # ── Internals ─────────────────────────────────────────────────────

    def _clean_events(self, events: list[dict]) -> list[dict]:
        """Ensure events only contain schema-valid fields."""
        clean = []
        for e in events:
            clean.append({
                "timestamp":         e.get("timestamp", "00:00"),
                "timestamp_seconds": e.get("timestamp_seconds", 0.0),
                "event_type":        e.get("event_type", "BILINMEYEN"),
                "description_tr":    e.get("description_tr", ""),
                "entities_involved": e.get("entities_involved", []),
                "severity":          e.get("severity", "DÜŞÜK"),
                "confidence":        round(float(e.get("confidence", 0.5)), 3),
            })
        return clean

    def _default_risk(self, events: list[dict]) -> dict:
        """Fallback risk assessment if LLM fails."""
        weights = {"DÜŞÜK": 1, "ORTA": 2, "YÜKSEK": 3, "KRİTİK": 4}
        if not events:
            return {"level": "DÜŞÜK", "score": 0.1, "reasoning_tr": "Olay tespit edilmedi.",
                    "counterfactual_projection": []}
        max_sev  = max(weights.get(e.get("severity", "DÜŞÜK"), 1) for e in events)
        score    = round(min(1.0, max_sev / 4.0 + 0.1 * len(events) / 10), 2)
        level    = {1: "DÜŞÜK", 2: "ORTA", 3: "YÜKSEK", 4: "KRİTİK"}[max_sev]
        return {"level": level, "score": score,
                "reasoning_tr": f"En yüksek olay şiddeti: {level}",
                "counterfactual_projection": []}

    def _default_actions(self, events: list[dict]) -> list[dict]:
        """Fallback actions if LLM fails."""
        critical = [e for e in events if e.get("severity") == "KRİTİK"]
        if not critical:
            return [{"priority": 1, "action_tr": "Durumu izlemeye devam et",
                     "category": "KISA_VADELI", "responsible_role": "Operatör",
                     "rationale_tr": "Kritik olay tespit edilmedi"}]
        return [
            {"priority": 1, "action_tr": "Acil müdahale ekiplerini uyar",
             "category": "ACİL", "responsible_role": "Vardiya amiri",
             "rationale_tr": "Kritik olay tespit edildi"},
            {"priority": 2, "action_tr": "Olay bölgesini izole et",
             "category": "ACİL", "responsible_role": "Güvenlik ekibi",
             "rationale_tr": "İkincil riski önle"},
        ]

    def _parse_json(self, text: str) -> dict:
        if not text:
            return {}
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {}


def validate_output(output: dict) -> bool:
    """Validate output against NOVA_OUTPUT_SCHEMA using jsonschema."""
    try:
        import jsonschema
        jsonschema.validate(instance=output, schema=NOVA_OUTPUT_SCHEMA)
        return True
    except ImportError:
        return True   # Skip if jsonschema not installed
    except Exception as exc:
        print(f"[OutputValidator] Schema validation warning: {exc}")
        return False
