"""
Slow Track Understanding — Qwen2-VL-7B via vLLM
Deep scene understanding for active/critical keyframes only.
"""

from __future__ import annotations
import base64
import json
import re
import cv2
import numpy as np
from typing import Optional
from openai import OpenAI


SLOW_TRACK_SYSTEM = (
    "Sen bir operasyonel güvenlik analisti yapay zeka ajanısın. "
    "Saha kameralarından gelen video karelerini analiz ederek; kişiler arası "
    "etkileşimleri, tehlikeli durumları, nesneleri ve anormal olayları "
    "tespit edersin. Düşük seviyeli algı çıktılarını (nesne/kişi tespiti "
    "gibi) yüksek seviyeli olay yorumuna dönüştürürsün, yani bağlamsal "
    "çıkarım yaparsın. Yanıtların daima açık, anlaşılır ve bağlama uygun "
    "Türkçe olmalıdır. Sadece istenen JSON formatında yanıt ver; JSON "
    "dışında hiçbir ek metin, açıklama veya yorum ekleme."
)
 
SLOW_TRACK_PROMPT = """Zaman damgası: {timestamp:.1f}s
 
Otomatik algılama sonuçları:
{fast_context}
 
Bu kare için aşağıdaki soruları yanıtla:
1. Sahnedeki kişiler arasındaki etkileşim nedir?
2. Tehlikeli durum veya nesne var mı? Varsa ne tür bir risk oluşturuyor?
3. Sahnenin genel bağlamı nedir (normal / anormal)?
4. Bir önceki kareye göre dikkat çekici bir değişiklik var mı?
 
Yanıt formatı (SADECE JSON, başka hiçbir şey yazma):
{{
  "scene_context": "...",
  "interactions": ["..."],
  "hazards": ["..."],
  "notable_changes": "...",
  "is_anomalous": true/false,
  "entities": [
    {{"id": "...", "description": "...", "interaction": "..."}}
  ]
}}"""
 





class SlowTrackUnderstanding:

    def __init__(
        self,
        vllm_url: str,
        model_id: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        max_image_dim: int = 1024,
    ):
        self.client = OpenAI(base_url=vllm_url, api_key="not-needed")
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_image_dim = max_image_dim

        self._total_calls = 0
        self._error_count = 0

    # ── Public API ────────────────────────────────────────────────────

    def process(
        self,
        frame: np.ndarray,
        timestamp: float,
        context: Optional[dict] = None,
    ) -> dict:
        """Deep analysis of one keyframe. Returns structured understanding."""
        self._total_calls += 1
        image_b64 = self._encode_frame(frame)
        fast_ctx  = self._format_context(context)
        prompt    = SLOW_TRACK_PROMPT.format(
            timestamp=timestamp, fast_context=fast_ctx
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": SLOW_TRACK_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}"
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    },
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            raw = resp.choices[0].message.content
            result = self._parse_json(raw)
            result["timestamp"] = timestamp
            result["error"] = None
            return result

        except Exception as exc:
            self._error_count += 1
            return {
                "timestamp": timestamp,
                "scene_context": f"Analiz hatası: {str(exc)[:120]}",
                "interactions": [],
                "hazards": [],
                "notable_changes": "",
                "is_anomalous": False,
                "entities": [],
                "error": str(exc),
            }

    def analyze_region(
        self,
        frame: np.ndarray,
        bbox: list[float],
        timestamp: float,
        question: str = "Bu bölgede ne görüyorsun? Tehlikeli bir durum var mı?",
    ) -> dict:
        """Zoom into a spatial region and analyze (agent tool use)."""
        x1, y1, x2, y2 = (int(v) for v in bbox)
        pad = 20
        h, w = frame.shape[:2]
        region = frame[
            max(0, y1 - pad): min(h, y2 + pad),
            max(0, x1 - pad): min(w, x2 + pad),
        ]
        if region.size == 0:
            return {"timestamp": timestamp, "bbox": bbox,
                    "analysis": "Bölge çıkarılamadı."}

        b64 = self._encode_frame(region)
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": SLOW_TRACK_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{b64}"
                                },
                            },
                            {"type": "text", "text": question},
                        ],
                    },
                ],
                max_tokens=256,
                temperature=0.1,
            )
            analysis = resp.choices[0].message.content
        except Exception as exc:
            analysis = f"Bölge analiz hatası: {exc}"

        return {"timestamp": timestamp, "bbox": bbox, "analysis": analysis}

    @property
    def stats(self) -> dict:
        return {
            "total_calls": self._total_calls,
            "error_count": self._error_count,
        }

    # ── Internals ─────────────────────────────────────────────────────

    def _encode_frame(self, frame: np.ndarray) -> str:
        h, w = frame.shape[:2]
        if max(h, w) > self.max_image_dim:
            scale = self.max_image_dim / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        _, buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        return base64.b64encode(buf).decode("utf-8")

    def _format_context(self, ctx: Optional[dict]) -> str:
        if not ctx or not ctx.get("entities"):
            return "Tespit edilen varlık yok."
        lines = []
        for e in ctx["entities"]:
            lines.append(
                f"- {e['id']} ({e['class']}): poz={e.get('pose','?')}, "
                f"bölge={e.get('zone','?')}, güven={e.get('confidence',0):.2f}"
            )
        return "\n".join(lines)

    def _parse_json(self, text: str) -> dict:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {
            "scene_context": text[:300],
            "interactions": [],
            "hazards": [],
            "notable_changes": "",
            "is_anomalous": False,
            "entities": [],
        }
