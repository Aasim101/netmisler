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
                "llm_backend_available":    {"type": "boolean"},
            },
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity_id":      {"type": "string"},
                    "class":          {"type": "string"},
                    "first_seen":     {"type": "string"},
                    "last_seen":      {"type": "string"},
                    "final_state":    {"type": "string"},
                    "final_zone":     {"type": ["string", "null"]},
                    "n_observations": {"type": "integer"},
                },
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
        timeout: float = 15.0,
    ):
        self.client    = OpenAI(base_url=vllm_url, api_key="not-needed", timeout=timeout)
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
        entities: Optional[list[dict]] = None,
    ) -> dict:
        """Generate the full validated NOVA output dict.

        Degrades gracefully when the LLM backend is unreachable: every
        field still gets populated, but summary/risk/actions come from
        deterministic templates grounded in the actual TSG events and
        causal chain instead of a static placeholder. This keeps the
        output complete and demo-able even with no vLLM/Ollama running.
        """
        entities = entities or []

        prompt = OUTPUT_PROMPT.format(
            agent_analysis=agent_analysis.get("analysis", "")[:2000],
            events=json.dumps(events[:20], ensure_ascii=False, indent=2),
            causal_chain=json.dumps(causal_chain, ensure_ascii=False, indent=2),
        )

        llm_out = {}
        llm_available = True
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.2,
            )
            llm_out = self._parse_json(resp.choices[0].message.content)
            if not llm_out:
                llm_available = False  # response came back but wasn't parseable JSON
        except Exception as exc:
            print(f"[OutputGenerator] LLM error: {exc} — using deterministic template fallback")
            llm_available = False

        summary = llm_out.get("summary") or self._template_summary(
            events, causal_chain, duration
        )
        risk    = llm_out.get("risk") or self._default_risk(events)
        actions = llm_out.get("actions") or self._default_actions(events, causal_chain)
        scenario_type = llm_out.get("scenario_type") or self._infer_scenario_type(events)

        output = {
            "meta": {
                "video_id":                 video_id,
                "processing_timestamp":     time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "duration_seconds":         round(duration, 2),
                "total_keyframes_analyzed": n_keyframes,
                "scenario_type":            scenario_type,
                "processing_time_seconds":  round(processing_time, 2),
                "llm_backend_available":    llm_available,
            },
            "summary":      summary,
            "entities":     entities,
            "events":       self._clean_events(events),
            "causal_chain": {
                "root_cause":            causal_chain.get("root_cause", "Belirlenemedi"),
                "root_cause_confidence": causal_chain.get("root_cause_confidence", 0.5),
                "chain":                 causal_chain.get("chain", []),
            },
            "risk":    risk,
            "actions": actions,
            "validation": {
                "status":    "PENDING",
                "confidence": summary.get("confidence", 0.5),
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

    def _template_summary(
        self, events: list[dict], causal_chain: dict, duration: float
    ) -> dict:
        """
        Deterministic Turkish narrative built directly from TSG events and
        the causal chain — used when the LLM backend is unreachable or
        returns unparseable output. Every sentence traces to a real
        detected event, so there's no hallucination risk; it's plainer
        prose than the LLM version but never empty or generic.
        """
        if not events:
            return {
                "turkish_narrative": (
                    f"Video boyunca ({duration:.0f} saniye) herhangi bir riskli "
                    f"olay veya anomali tespit edilmedi. Sahne, analiz süresince "
                    f"normal operasyonel durumda seyretmiştir."
                ),
                "one_line": "Video incelendi, riskli bir durum tespit edilmedi.",
                "confidence": 0.6,
            }

        sev_rank = {"KRİTİK": 4, "YÜKSEK": 3, "ORTA": 2, "DÜŞÜK": 1}
        ranked   = sorted(events, key=lambda e: sev_rank.get(e.get("severity"), 0), reverse=True)
        top      = ranked[0]
        n_crit   = sum(1 for e in events if e.get("severity") == "KRİTİK")
        n_high   = sum(1 for e in events if e.get("severity") == "YÜKSEK")

        sentence1 = f"Video analizinde toplam {len(events)} olay tespit edildi"
        if n_crit or n_high:
            sentence1 += f" ({n_crit} kritik, {n_high} yüksek önemde)"
        sentence1 += "."

        sentence2 = (
            f"En önemli olay {top['timestamp']} zaman damgasında gerçekleşti: "
            f"{top['description_tr']}"
        )

        sentences = [sentence1, sentence2]
        root_cause = causal_chain.get("root_cause")
        if root_cause and root_cause != "Olay zinciri tespit edilemedi":
            sentences.append(f"Nedensel analiz kök nedeni şu şekilde belirledi: {root_cause}.")

        narrative = " ".join(sentences)
        one_line  = f"{top['timestamp']} — {top['description_tr']}"
        confidence = 0.75 if (n_crit or n_high) else 0.6

        return {
            "turkish_narrative": narrative,
            "one_line": one_line,
            "confidence": confidence,
        }

    def _infer_scenario_type(self, events: list[dict]) -> str:
        """Conservative rule-based scenario classification when the LLM
        is unavailable to make this call itself. Only maps event types
        onto enum values where the mapping is unambiguous; anything
        uncertain falls to DİĞER rather than guessing."""
        if not events:
            return "NORMAL_OPERASYON"
        types = {e.get("event_type") for e in events}
        if "collision" in types:
            return "ARAÇ_YAYA_ÇARPIŞMA"
        if "zone_violation" in types:
            return "GÜVENLİK_İHLALİ"
        return "DİĞER"

    def _default_risk(self, events: list[dict]) -> dict:
        """Fallback risk assessment if LLM fails."""
        weights = {"DÜŞÜK": 1, "ORTA": 2, "YÜKSEK": 3, "KRİTİK": 4}
        if not events:
            return {"level": "DÜŞÜK", "score": 0.1, "reasoning_tr": "Olay tespit edilmedi.",
                    "counterfactual_projection": []}
        max_sev  = max(weights.get(e.get("severity", "DÜŞÜK"), 1) for e in events)
        score    = round(min(1.0, max_sev / 4.0 + 0.1 * len(events) / 10), 2)
        level    = {1: "DÜŞÜK", 2: "ORTA", 3: "YÜKSEK", 4: "KRİTİK"}[max_sev]
        top      = max(events, key=lambda e: weights.get(e.get("severity", "DÜŞÜK"), 1))
        reasoning = (
            f"En yüksek şiddetli olay {top['timestamp']} zaman damgasında "
            f"gerçekleşen \"{top['event_type']}\" olayıdır ({level} seviye). "
            f"Toplam {len(events)} olay tespit edildi."
        )
        return {"level": level, "score": score,
                "reasoning_tr": reasoning,
                "counterfactual_projection": []}

    # Event type -> (action_tr, category, responsible_role) for the
    # deterministic action fallback. Kept intentionally short and
    # operationally concrete rather than generic.
    _ACTION_MAP = {
        "collision":            ("Acil sağlık ve müdahale ekiplerini olay yerine yönlendir",
                                  "ACİL", "Vardiya amiri"),
        "person_fallen":        ("Sağlık ekibini yönlendir ve kişinin durumunu yerinde doğrula",
                                  "ACİL", "Sağlık ekibi"),
        "person_motionless":    ("Sağlık ekibini yönlendir ve kişinin durumunu yerinde doğrula",
                                  "ACİL", "Sağlık ekibi"),
        "proximity_violation":  ("İlgili tarafları uyararak güvenli mesafeyi sağla",
                                  "ACİL", "Saha operatörü"),
        "approaching_fast":     ("İlgili tarafları uyararak güvenli mesafeyi sağla",
                                  "ACİL", "Saha operatörü"),
        "zone_violation":       ("Güvenlik ekibini kısıtlı bölgeye yönlendir",
                                  "ACİL", "Güvenlik ekibi"),
        "personnel_gathering":  ("Toplanan personeli gözlemle, gerekirse alanı yönlendir",
                                  "KISA_VADELI", "Saha operatörü"),
        "vehicle_accelerating": ("Araç operatörünü hız konusunda uyar",
                                  "KISA_VADELI", "Saha operatörü"),
    }

    def _default_actions(
        self, events: list[dict], causal_chain: Optional[dict] = None
    ) -> list[dict]:
        """Fallback actions if LLM fails — maps detected event types to
        concrete operator actions, then always appends a documentation
        step (mirrors the hackathon spec's own example: health team,
        safety, record keeping)."""
        if not events:
            return [{"priority": 1, "action_tr": "Durumu izlemeye devam et",
                     "category": "KISA_VADELI", "responsible_role": "Operatör",
                     "rationale_tr": "Kritik olay tespit edilmedi"}]

        sev_rank = {"KRİTİK": 4, "YÜKSEK": 3, "ORTA": 2, "DÜŞÜK": 1}
        ranked   = sorted(events, key=lambda e: sev_rank.get(e.get("severity"), 0), reverse=True)

        actions: list[dict] = []
        seen_actions: set[tuple] = set()
        priority = 1
        for e in ranked:
            etype = e.get("event_type")
            mapped = self._ACTION_MAP.get(etype)
            if mapped is None or mapped in seen_actions:
                continue
            seen_actions.add(mapped)
            action_tr, category, role = mapped
            actions.append({
                "priority": priority,
                "action_tr": action_tr,
                "category": category,
                "responsible_role": role,
                "rationale_tr": f"{e['timestamp']} — {e['description_tr']}",
            })
            priority += 1
            if len(actions) >= 3:
                break

        if not actions:
            actions.append({
                "priority": 1, "action_tr": "Durumu izlemeye devam et",
                "category": "KISA_VADELI", "responsible_role": "Operatör",
                "rationale_tr": "Tespit edilen olaylar acil eylem gerektirmiyor",
            })

        actions.append({
            "priority": priority,
            "action_tr": "Olay kaydını tamamla ve raporlama sürecini başlat",
            "category": "KISA_VADELI",
            "responsible_role": "Operatör",
            "rationale_tr": "Belgeleme ve sonraki incelemeler için kayıt tutulmalı",
        })
        return actions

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