"""
Self-Reflective Validation Layer
Runs a structured critique pass on the initial NOVA output.
Selectively refines problematic sections before finalizing.
"""

from __future__ import annotations
import json
import re
from dataclasses import dataclass
from openai import OpenAI


CRITIQUE_PROMPT = """Sen bir kıdemli güvenlik analisti ve kalite kontrol uzmanısın.
Aşağıdaki video analiz raporunu eleştirel gözle değerlendir.

[RAPOR]
{report}
[/RAPOR]

Kontrol listesi:
1. KAPSAM: Zaman damgaları arasında mantıksız boşluk var mı? Kaçırılmış zaman dilimi?
2. NEDENSELLİK: Olay zinciri mantıksal mı? Kanıtlanmamış nedensel iddia?
3. RİSK: "{risk_level}" seviyesi orantılı mı? Düşük veya abartılı mı?
4. EYLEMLER: Kritik bir eylem adımı atlanmış mı?
5. DİL: Türkçe anlatım açık, doğal ve bağlama uygun mu?
6. GÜVEN: Raporun doğruluk ve yeterliliğine 0.0-1.0 puan ver.

SADECE JSON yanıt ver:
{{
  "scope_issues":    "...",
  "causal_issues":   "...",
  "risk_issues":     "...",
  "action_gaps":     "...",
  "language_issues": "...",
  "confidence_score": 0.XX,
  "confidence_rationale": "...",
  "critical_problems_found": true/false,
  "requires_revision": ["alan1", "alan2"]
}}"""

REVISION_PROMPT = """Aşağıdaki güvenlik raporunda sorunlar tespit edildi:

[SORUNLAR]
{issues}
[/SORUNLAR]

[MEVCUT RAPOR]
{report}
[/MEVCUT RAPOR]

Yalnızca sorunlu alanları düzelt. Doğru kısımları değiştirme.
Düzeltilmiş raporu eksiksiz JSON olarak ver.
Değiştirdiğin alanlar için "_changes" listesi ekle."""


@dataclass
class CritiqueResult:
    confidence_score: float
    critical_problems: bool
    requires_revision: list[str]
    raw: dict


class SelfReflector:

    def __init__(
        self,
        vllm_url: str,
        model_id: str,
        revision_threshold: float = 0.72,
        max_tokens: int = 600,
        timeout: float = 15.0,
    ):
        self.client    = OpenAI(base_url=vllm_url, api_key="not-needed", timeout=timeout)
        self.model_id  = model_id
        self.threshold = revision_threshold
        self.max_tokens = max_tokens

    def validate(self, output: dict) -> dict:
        """Run critique and conditionally refine. Returns validated output."""
        critique = self._critique(output)

        if (
            not critique.critical_problems
            and critique.confidence_score >= self.threshold
        ):
            output["validation"] = {
                "status":    "PASSED",
                "confidence": round(critique.confidence_score, 3),
                "critique_summary": (
                    critique.raw.get("confidence_rationale")
                    or "Kritik sorun bulunamadı."
                ),
            }
            return output

        # Problems found — attempt targeted revision
        revised    = self._revise(output, critique)
        re_crit    = self._critique(revised)
        final      = revised if "events" in revised else output

        final["validation"] = {
            "status":              "REFINED" if "events" in revised else "LOW_CONFIDENCE",
            "confidence":          round(re_crit.confidence_score, 3),
            "original_confidence": round(critique.confidence_score, 3),
            "issues_corrected":    critique.requires_revision,
            "critique_summary":    re_crit.raw.get("confidence_rationale", ""),
        }
        return final

    # ── Internals ─────────────────────────────────────────────────────

    def _critique(self, output: dict) -> CritiqueResult:
        prompt = CRITIQUE_PROMPT.format(
            report=json.dumps(output, ensure_ascii=False, indent=2),
            risk_level=output.get("risk", {}).get("level", "BELİRSİZ"),
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.1,
            )
            raw  = self._parse_json(resp.choices[0].message.content)
        except Exception:
            raw  = {}

        return CritiqueResult(
            confidence_score   = float(raw.get("confidence_score", 0.70)),
            critical_problems  = bool(raw.get("critical_problems_found", False)),
            requires_revision  = raw.get("requires_revision", []),
            raw                = raw,
        )

    def _revise(self, output: dict, critique: CritiqueResult) -> dict:
        issues_str = json.dumps(
            {k: critique.raw.get(k, "")
             for k in ["scope_issues", "causal_issues",
                       "risk_issues", "action_gaps", "language_issues"]},
            ensure_ascii=False,
        )
        prompt = REVISION_PROMPT.format(
            issues=issues_str,
            report=json.dumps(output, ensure_ascii=False, indent=2),
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
                temperature=0.2,
            )
            revised = self._parse_json(resp.choices[0].message.content)
            return revised if revised else output
        except Exception:
            return output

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
