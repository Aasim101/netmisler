"""
ReAct Agentic Core
LLM-powered agent with video-specific tools.
Reason → Act (tool call) → Observe → Iterate.
"""

from __future__ import annotations
import json
import re
from typing import Any, Callable, Optional
from openai import OpenAI


SYSTEM_PROMPT = """Sen bir operasyonel güvenlik analisti yapay zeka ajanısın.
Video analizinden elde edilen verileri değerlendirerek kapsamlı bir güvenlik
raporu ve karar destek çıktısı oluşturuyorsun. Sistem tamamen yerel ortamda
(offline) çalışır; dış API veya bulut servisine bağımlılığın yoktur.
 
DÜŞÜN -> KARAR VER -> GÖZLEMLE döngüsünü kullan:
 
Düşün: [Durumu analiz et ve ne yapman gerektiğine karar ver]
Eylem: arac_adi({{"parametre": "deger"}})
Gözlem: [Araç sonucu burada gösterilecek]
... (gerektiği kadar tekrarla)
Son Cevap: [Yeterli bilgiye ulaştığında analizi tamamla ve özetle]
 
Mevcut araçlar:
{tool_descriptions}
 
ÖNEMLİ KURALLAR:
- Her adımda yalnızca tek bir araç çağır, sonucu bekle ve ona göre devam et.
- "Son Cevap:" ile bitirdiğinde analiz tamamlanmış sayılır.
- Kritik olaylar (kaza, yaralanma, izinsiz giriş, riskli davranış vb.) için
  mutlaka ilgili araçları kullanarak zaman damgası, olay türü, risk seviyesi
  ve aksiyon önerisini netleştir.
- Olayları yalnızca tespit etmekle yetinme; önemini ve olası etkilerini de
  değerlendir (düşük seviyeli algı ile yüksek seviyeli çıkarım arasında
  köprü kur).
- Son Cevap; zaman damgalı olay listesi, genel video özeti, risk
  değerlendirmesi ve operatöre yönelik aksiyon önerilerini içeren
  yapılandırılmış JSON formatında olmalıdır, örneğin:
  {{
    "summary": "...",
    "events": [{{"time": "00:15", "event": "..."}}],
    "risk": "Düşük | Orta | Yüksek",
    "actions": ["..."]
  }}
- Tüm çıktıların Türkçe, açık ve operatörün hızlı karar almasını destekleyecek
  şekilde anlaşılır olması zorunludur.
- Emin olmadığın bilgiyi uydurma; veri yetersizse bunu açıkça belirt."""


class ReActAgent:

    def __init__(
        self,
        vllm_url: str,
        model_id: str,
        tool_registry: dict[str, Callable],
        max_iterations: int = 8,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: float = 15.0,
    ):
        # Short timeout matters here: with no server running (e.g. local
        # CPU testing) the SDK default of 600s would make every iteration
        # hang for 10 minutes before falling back. 15s is generous for a
        # live Ollama/vLLM server, short enough to fail fast otherwise.
        self.client = OpenAI(base_url=vllm_url, api_key="not-needed", timeout=timeout)
        self.model_id = model_id
        self.tools = tool_registry
        self.max_iter = max_iterations
        self.temperature = temperature
        self.max_tokens = max_tokens

    def run(self, context: dict) -> dict:
        """
        Run the ReAct loop on the given video analysis context.
        Returns structured analysis dict.

        If the LLM backend is unreachable (no vLLM/Ollama server running —
        e.g. local CPU testing without a model server), this degrades
        gracefully instead of raising: it returns status="unavailable" so
        the pipeline continues into stages 6-7, which fall back to the
        deterministic TSG/causal-chain data and rule-based templates.
        A prior successful iteration's partial reasoning is preserved
        rather than discarded if the connection drops mid-loop.
        """
        tool_descriptions = self._format_tool_descriptions()
        messages = self._build_initial_messages(context, tool_descriptions)
        iteration_log: list[dict] = []

        for i in range(self.max_iter):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stop=["Gözlem:"],
                )
            except Exception as exc:
                print(f"[ReActAgent] LLM unreachable ({exc}) — "
                      f"skipping agent reasoning, deterministic pipeline continues")
                if iteration_log:
                    # We made partial progress before the connection dropped —
                    # synthesize from what we have rather than discard it.
                    synthesis = self._force_synthesis(messages)
                    return {"analysis": synthesis, "iterations": iteration_log,
                            "status": "unavailable", "error": str(exc)}
                return {"analysis": "", "iterations": [], "status": "unavailable",
                        "error": str(exc)}

            assistant_text = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": assistant_text})
            iteration_log.append({"iteration": i + 1, "thought": assistant_text})

            if "Son Cevap:" in assistant_text:
                final = self._extract_final_answer(assistant_text)
                return {"analysis": final, "iterations": iteration_log, "status": "complete"}

            tool_result = self._execute_tool(assistant_text, context)
            obs = f"Gözlem: {json.dumps(tool_result, ensure_ascii=False, indent=2)}"
            messages.append({"role": "user", "content": obs})
            iteration_log[-1]["tool_result"] = tool_result

        # Max iterations reached — force synthesis
        synthesis = self._force_synthesis(messages)
        return {"analysis": synthesis, "iterations": iteration_log, "status": "max_iter"}

    # ── Internal helpers ──────────────────────────────────────────────

    def _build_initial_messages(
        self, context: dict, tool_descriptions: str
    ) -> list[dict]:
        system = SYSTEM_PROMPT.replace("{tool_descriptions}",tool_descriptions)

        events_str = json.dumps(context.get("events", []),
                                ensure_ascii=False, indent=2)
        causal_str = json.dumps(context.get("causal_chain", {}),
                                ensure_ascii=False, indent=2)
        n_kf     = len(context.get("keyframes", []))
        duration = context.get("keyframes", [{}])[-1].get("timestamp", 0) if context.get("keyframes") else 0

        user_content = f"""Video analizi için aşağıdaki bilgiler mevcut:

Tespit edilen olaylar (zaman sıralı):
{events_str}

Nedensel zincir:
{causal_str}

Video süresi: {duration:.1f} saniye
Analiz edilen anahtar kare sayısı: {n_kf}

Kapsamlı bir güvenlik analizi yap:
1. Tüm kritik olayları araçlarla doğrula
2. Risk seviyesini belirle ve gerekçelendir
3. Karşı olgusal risk projeksiyonu yap
4. Uygulanabilir eylem önerileri sun

Son Cevap olarak aşağıdaki yapıda ver:
- Özet (Türkçe)
- Olaylar listesi (zaman damgalı)
- Risk seviyesi ve gerekçe
- Karşı olgusal projeksiyon (2-3 olası gelecek senaryo)
- Eylem önerileri (öncelik sıralı)
- Nedensel zincir açıklaması"""

        return [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ]

    def _execute_tool(self, text: str, context: dict) -> Any:
        match = re.search(r"Eylem:\s*(\w+)\s*\((.*?)\)(?:\s|$)", text, re.DOTALL)
        if not match:
            return {"error": "Araç çağrısı ayrıştırılamadı", "text": text[:200]}

        tool_name  = match.group(1).strip()
        params_str = match.group(2).strip()

        if tool_name not in self.tools:
            return {"error": f"Bilinmeyen araç: {tool_name}",
                    "available": list(self.tools.keys())}
        try:
            params = {}
            if params_str:
                params = json.loads(
                    params_str if params_str.startswith("{") else f"{{{params_str}}}"
                )
            # Inject context for tools that need it
            tool_fn = self.tools[tool_name]
            return tool_fn(context=context, **params)
        except json.JSONDecodeError as exc:
            return {"error": f"Parametre ayrıştırma hatası: {exc}"}
        except Exception as exc:
            return {"error": f"Araç çalıştırma hatası: {exc}"}

    def _extract_final_answer(self, text: str) -> str:
        idx = text.find("Son Cevap:")
        return text[idx + len("Son Cevap:"):].strip() if idx >= 0 else text.strip()

    def _force_synthesis(self, messages: list[dict]) -> str:
        messages_copy = list(messages)
        messages_copy.append({
            "role": "user",
            "content": (
                "Maksimum iterasyon sayısına ulaşıldı. "
                "Şimdiye kadar toplanan bilgilere dayanarak "
                "Son Cevap'ını ver."
            ),
        })
        try:
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=messages_copy,
                temperature=0.2,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content or "Analiz tamamlanamadı."
        except Exception:
            return "Analiz tamamlanamadı (iterasyon limiti aşıldı)."

    def _format_tool_descriptions(self) -> str:
        descriptions = {
            "get_event_list":    "Tespit edilen tüm olayları ve nedensel zinciri getir. Parametre yok.",
            "analyze_frame":     'Belirli bir zaman damgasındaki kareyi VLM ile analiz et. {"timestamp": float}',
            "zoom_region":       'Bir karenin belirli bölgesini yakınlaştırarak analiz et. {"timestamp": float, "bbox": [x1,y1,x2,y2]}',
            "check_entity_pose": 'Belirli zaman damgasındaki kişilerin poz bilgisini getir. {"timestamp": float}',
            "track_entity":      'Belirli bir varlığın video boyunca izini getir. {"entity_id": str, "t_start": float, "t_end": float}',
            "retrieve_scenario": 'Bilgi tabanından benzer senaryoları getir. {"description": str}',
            "project_risk":      'Mevcut durumun olası gelecek sonuçlarını tahmin et. {"situation": str, "duration_minutes": int}',
        }
        lines = []
        for name, desc in descriptions.items():
            if name in self.tools:
                lines.append(f"- {name}: {desc}")
        return "\n".join(lines)