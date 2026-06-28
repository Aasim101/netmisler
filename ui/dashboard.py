"""
NOVA Gradio Dashboard
Panel-ready demo interface.
NOVA_MODE=demo → instant cache replay (no GPU needed)
NOVA_MODE=full → live analysis via API
"""

from __future__ import annotations
import os
import json
import gradio as gr

NOVA_MODE = os.environ.get("NOVA_MODE", "demo")
NOVA_API  = os.environ.get("NOVA_API",  "http://localhost:8000")

# ── Demo mode setup ───────────────────────────────────────────────────

_runner       = None
_demo_choices = {}

if NOVA_MODE == "demo":
    try:
        from nova.demo.cache_runner import DemoCacheRunner
        _runner = DemoCacheRunner(cache_dir="cache/")
        demos   = _runner.get_available_demos()
        _demo_choices = {d["description"]: d["video_id"] for d in demos}
        print(f"[Dashboard] Demo mode: {len(_demo_choices)} cached scenarios")
    except Exception as exc:
        print(f"[Dashboard] Cache load warning: {exc}")
        _demo_choices = {}


# ── Format helpers ────────────────────────────────────────────────────

SICON = {"KRİTİK": "🔴", "YÜKSEK": "🟠", "ORTA": "🟡", "DÜŞÜK": "🟢"}
CICON = {"ACİL": "🚨", "KISA_VADELI": "⏰", "UZUN_VADELI": "📅"}
VICON = {"PASSED": "✅", "REFINED": "🔄", "LOW_CONFIDENCE": "⚠️"}


def _fmt_summary(r: dict) -> str:
    s   = r.get("summary", {})
    m   = r.get("meta", {})
    return (
        f"## 📋 Video Özeti\n\n"
        f"{s.get('turkish_narrative', '')}\n\n"
        f"---\n"
        f"**Senaryo:** `{m.get('scenario_type','?')}` · "
        f"**Süre:** {m.get('duration_seconds',0):.0f}s · "
        f"**Kare:** {m.get('total_keyframes_analyzed',0)} · "
        f"**İşlem:** {m.get('processing_time_seconds',0):.1f}s · "
        f"**Güven:** {s.get('confidence',0):.0%}"
    )


def _fmt_events(r: dict) -> str:
    events = r.get("events", [])
    if not events:
        return "## 🕐 Olaylar\n\n*Olay tespit edilmedi.*"
    lines = ["## 🕐 Zaman Damgalı Olaylar\n"]
    for e in events:
        icon = SICON.get(e.get("severity", ""), "⚪")
        lines.append(
            f"{icon} **{e['timestamp']}** — {e['description_tr']}  \n"
            f"  *Tip: `{e['event_type']}` · Güven: {e.get('confidence',0):.0%}*\n"
        )
    return "\n".join(lines)


def _fmt_risk(r: dict) -> str:
    risk = r.get("risk", {})
    lvl  = risk.get("level", "?")
    icon = SICON.get(lvl, "⚪")
    lines = [
        f"## {icon} Risk Değerlendirmesi\n",
        f"**Seviye:** {lvl} &nbsp;|&nbsp; **Skor:** {risk.get('score',0):.2f}\n",
        f"**Gerekçe:** {risk.get('reasoning_tr','')}\n",
        "\n### 🔭 Karşı Olgusal Projeksiyon\n",
    ]
    for cf in risk.get("counterfactual_projection", []):
        lines.append(
            f"- **{cf.get('probability',0):.0%}** ({cf.get('timeframe','')}) — "
            f"{cf.get('scenario','')}"
        )
    return "\n".join(lines)


def _fmt_actions(r: dict) -> str:
    actions = r.get("actions", [])
    if not actions:
        return "## ⚡ Eylem Önerileri\n\n*Eylem önerisi yok.*"
    lines = ["## ⚡ Eylem Önerileri\n"]
    for a in actions:
        cat  = a.get("category", "")
        icon = CICON.get(cat, "▪️")
        lines.append(
            f"**{a.get('priority','-')}.** {icon} {a.get('action_tr','')}\n"
            f"  *Sorumlu: {a.get('responsible_role','')}*  \n"
            f"  _{a.get('rationale_tr','')}_\n"
        )
    return "\n".join(lines)


def _fmt_causal(r: dict) -> str:
    cc = r.get("causal_chain", {})
    lines = [
        "## 🔗 Nedensel Olay Zinciri\n",
        f"**Kök Neden** (güven: {cc.get('root_cause_confidence',0):.0%}):  \n"
        f"{cc.get('root_cause','Belirlenemedi')}\n",
        "\n**Zincir:**\n",
    ]
    for i, step in enumerate(cc.get("chain", [])):
        lines.append(f"{i+1}. {step}\n")
    return "\n".join(lines)


def _fmt_validation(r: dict) -> str:
    val  = r.get("validation", {})
    st   = val.get("status", "?")
    icon = VICON.get(st, "❓")
    return (
        f"## {icon} Doğrulama\n\n"
        f"**Durum:** {st} &nbsp;|&nbsp; "
        f"**Güven:** {val.get('confidence',0):.0%}\n\n"
        f"{val.get('critique_summary','')}"
    )


# ── Core analysis function ────────────────────────────────────────────

def run_analysis(choice_or_file, progress=gr.Progress()):
    """Called when user clicks 'Analiz Et'."""

    if NOVA_MODE == "demo":
        # Demo cache mode
        video_id = _demo_choices.get(choice_or_file)
        if not video_id:
            error = f"Seçim bulunamadı: {choice_or_file}"
            return [error] + [""] * 5

        def on_prog(stage, pct):
            progress(pct, desc=stage)

        try:
            result = _runner.run(video_id, progress_callback=on_prog)
        except FileNotFoundError as exc:
            return [f"❌ {exc}"] + [""] * 5

    else:
        # Live API mode
        if not choice_or_file:
            return ["❌ Video dosyası seçilmedi."] + [""] * 5
        import requests
        progress(0.1, desc="Video yükleniyor...")
        try:
            with open(choice_or_file, "rb") as f:
                resp = requests.post(
                    f"{NOVA_API}/analyze/sync",
                    files={"video": (os.path.basename(choice_or_file), f, "video/mp4")},
                    timeout=600,
                )
            if resp.status_code != 200:
                return [f"❌ API Hatası: {resp.text[:300]}"] + [""] * 5
            result = resp.json()
        except Exception as exc:
            return [f"❌ Bağlantı hatası: {exc}"] + [""] * 5

    return [
        _fmt_summary(result),
        _fmt_events(result),
        _fmt_risk(result),
        _fmt_actions(result),
        _fmt_causal(result),
        _fmt_validation(result),
    ]


# ── Build UI ──────────────────────────────────────────────────────────

with gr.Blocks(
    title="NOVA — Operasyonel Video Zekası",
    theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    css="""
        .gradio-container { max-width: 1200px; margin: auto; }
        .mode-badge { font-size: 0.75rem; opacity: 0.6; }
    """,
) as demo:

    gr.Markdown(
        f"# 🎯 NOVA — Neuro-Operational Video Agent\n"
        f"**TEKNOFEST TYDA 2026 — Senaryo 3** "
        f"<span class='mode-badge'>| Mod: `{NOVA_MODE.upper()}`</span>"
    )

    with gr.Row():
        with gr.Column(scale=1):

            if NOVA_MODE == "demo" and _demo_choices:
                input_widget = gr.Dropdown(
                    choices=list(_demo_choices.keys()),
                    value=list(_demo_choices.keys())[0],
                    label="📹 Senaryo Seçin",
                    info="Önbelleğe alınmış analiz sonuçları",
                )
            elif NOVA_MODE == "demo":
                input_widget = gr.Textbox(
                    label="⚠️ Önbellek boş",
                    value="python scripts/precompute_demo.py komutunu çalıştırın",
                    interactive=False,
                )
            else:
                input_widget = gr.Video(
                    label="📹 Video Yükle (.mp4 / .avi / .mov)",
                )

            analyze_btn = gr.Button(
                "🚀 Analiz Et",
                variant="primary",
                size="lg",
            )

            gr.Markdown(
                "_Tüm işlemler yerel olarak gerçekleştirilir. "
                "Dış API bağlantısı yoktur._"
            )

        with gr.Column(scale=2):
            summary_out = gr.Markdown(label="Özet", value="*Analiz bekleniyor...*")

    with gr.Tabs():
        with gr.TabItem("📅 Olaylar"):
            events_out = gr.Markdown()
        with gr.TabItem("⚠️ Risk"):
            risk_out = gr.Markdown()
        with gr.TabItem("⚡ Eylemler"):
            actions_out = gr.Markdown()
        with gr.TabItem("🔗 Nedensel Zincir"):
            causal_out = gr.Markdown()
        with gr.TabItem("✅ Doğrulama"):
            validation_out = gr.Markdown()

    analyze_btn.click(
        fn=run_analysis,
        inputs=[input_widget],
        outputs=[
            summary_out, events_out, risk_out,
            actions_out, causal_out, validation_out,
        ],
    )


if __name__ == "__main__":
    print(f"[Dashboard] Starting in {NOVA_MODE.upper()} mode")
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("DASHBOARD_PORT", 7860)),
        share=False,
        quiet=False,
    )
