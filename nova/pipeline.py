"""
NOVA Pipeline — Main Orchestration
7-stage cascaded cognitive pipeline.
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Optional

from nova.sampling.adaptive_sampler import AdaptiveTemporalSampler
from nova.perception.fast_track     import FastTrackPerception
from nova.perception.slow_track     import SlowTrackUnderstanding
from nova.scene_graph.temporal_scene_graph import TemporalSceneGraph
from nova.scene_graph.causal_chain  import CausalChainBuilder
from nova.rari.retriever            import RARI
from nova.agent.react_agent         import ReActAgent
from nova.agent.tools.registry      import build_tool_registry
from nova.validation.self_reflector import SelfReflector
from nova.output.generator          import OutputGenerator, validate_output
from nova.distillation.screener     import DistilledScreener


class NOVAPipeline:

    def __init__(self, config: dict):
        self.config = config
        self._init_components()

    def _init_components(self):
        cfg = self.config
        llm_timeout = cfg.get("vllm", {}).get("timeout_seconds", 15.0)

        # Screener (optional)
        screener = None
        if cfg.get("perception", {}).get("use_screener", False):
            weights = cfg.get("models", {}).get("screener_weights")
            screener = DistilledScreener(
                weights_path=weights,
                threshold=cfg.get("perception", {}).get("screener_threshold", 0.35),
            )

        # Adaptive temporal sampler
        self.sampler = AdaptiveTemporalSampler(
            fps_quiet    = cfg["sampling"]["fps_quiet"],
            fps_active   = cfg["sampling"]["fps_active"],
            fps_critical = cfg["sampling"]["fps_critical"],
            peak_sigma   = cfg["sampling"]["peak_sigma"],
            window_sec   = cfg["sampling"]["window_sec"],
        )

        # Fast track
        self.fast_track = FastTrackPerception(
            yolo_model  = cfg["models"].get("yolo", "yolo11x.pt"),
            pose_model  = cfg["models"].get("yolo_pose", "yolo11x-pose.pt"),
            tracker     = cfg["perception"].get("tracker", "bytetrack.yaml"),
            confidence  = cfg["perception"]["confidence_threshold"],
            zones       = cfg.get("zones", {}),
            screener    = screener,
        )

        # Slow track (VLM)
        self.slow_track = SlowTrackUnderstanding(
            vllm_url    = cfg["vllm"]["qwen_vl_url"],
            model_id    = cfg["models"]["qwen_vl"],
            timeout     = llm_timeout,
        )

        # Scene graph + CEC
        self.tsg = TemporalSceneGraph(
            safety_thresholds = cfg["safety"]["proximity_thresholds"]
        )
        self.cec_builder = CausalChainBuilder(
            window_seconds  = cfg["causal"]["window_seconds"],
            min_confidence  = cfg["causal"]["min_confidence"],
        )

        # RARI
        self.rari = RARI(
            kb_path     = cfg["rari"]["kb_path"],
            index_path  = cfg["rari"]["index_path"],
            embed_model = cfg["rari"].get("embed_model", "intfloat/multilingual-e5-large"),
            top_k       = cfg["rari"].get("top_k", 3),
        )

        # LLM client (shared by agent, projector, output gen)
        from openai import OpenAI
        self._llm_client = OpenAI(
            base_url = cfg["vllm"]["qwen25_url"],
            api_key  = "not-needed",
            timeout  = llm_timeout,
        )

        # Tool registry
        tool_registry = build_tool_registry(
            slow_track  = self.slow_track,
            fast_track  = self.fast_track,
            tsg         = self.tsg,
            rari        = self.rari,
            llm_client  = self._llm_client,
            model_id    = cfg["models"]["qwen25"],
        )

        # ReAct agent
        self.agent = ReActAgent(
            vllm_url       = cfg["vllm"]["qwen25_url"],
            model_id       = cfg["models"]["qwen25"],
            tool_registry  = tool_registry,
            max_iterations = cfg["agent"]["max_iterations"],
            temperature    = cfg["agent"]["temperature"],
            timeout        = llm_timeout,
        )

        # Validator
        self.validator = SelfReflector(
            vllm_url           = cfg["vllm"]["qwen25_url"],
            model_id           = cfg["models"]["qwen25"],
            revision_threshold = cfg["validation"]["revision_threshold"],
            timeout            = llm_timeout,
        )

        # Output generator
        self.output_gen = OutputGenerator(
            vllm_url  = cfg["vllm"]["qwen25_url"],
            model_id  = cfg["models"]["qwen25"],
            timeout   = llm_timeout,
        )

    # ── Main entry point ──────────────────────────────────────────────

    def process(self, video_path: str, video_id: Optional[str] = None) -> dict:
        t_start   = time.time()
        video_id  = video_id or Path(video_path).stem

        print(f"\n{'='*50}")
        print(f" NOVA Processing: {video_id}")
        print(f"{'='*50}")

        # ── Stage 1: Adaptive Temporal Sampling ──────────────────────
        print("[1/7] Adaptive Temporal Sampling...")
        keyframes = self.sampler.sample(video_path)
        print(f"      → {len(keyframes)} keyframes "
              f"(critical: {sum(1 for k in keyframes if k['tier']=='critical')}, "
              f"active: {sum(1 for k in keyframes if k['tier']=='active')}, "
              f"quiet: {sum(1 for k in keyframes if k['tier']=='quiet')})")

        # ── Stage 2: Dual-Track Perception ───────────────────────────
        print("[2/7] Dual-Track Perception...")
        fast_results: list[dict] = []
        slow_results: list[dict] = []

        for kf in keyframes:
            fast = self.fast_track.process(kf["frame"], kf["timestamp"], tier=kf["tier"])
            fast_results.append(fast)

            # Slow track: only active/critical non-screened-out frames
            if kf["tier"] in ("critical", "active") and not fast.get("screened_out"):
                slow = self.slow_track.process(kf["frame"], kf["timestamp"], fast)
                slow_results.append(slow)

        print(f"      → {len(fast_results)} fast, {len(slow_results)} slow "
              f"(screener: {self.fast_track.screener is not None})")

        # ── Stage 3: Temporal Scene Graph ────────────────────────────
        print("[3/7] Building Temporal Scene Graph...")
        slow_map = {s["timestamp"]: s for s in slow_results}
        for fast in fast_results:
            slow = slow_map.get(fast["timestamp"])
            self.tsg.update(fast, slow)

        raw_events = self.tsg.get_all_events()
        entity_summary = self.tsg.get_entity_summary()
        print(f"      → {len(raw_events)} events emerged, "
              f"{len(entity_summary)} unique entities tracked")

        # ── Stage 4: Causal Event Chain ──────────────────────────────
        print("[4/7] Causal Event Chain...")
        causal_chain = self.cec_builder.build(raw_events)
        print(f"      → Root: {causal_chain['root_cause'][:60]}...")

        # ── Stage 5: ReAct Agent ─────────────────────────────────────
        print("[5/7] ReAct Agent reasoning...")
        agent_context = {
            "events":        raw_events,
            "causal_chain":  causal_chain,
            "fast_results":  fast_results,
            "slow_results":  slow_results,
            "keyframes":     keyframes,
            "video_path":    video_path,
        }
        agent_analysis = self.agent.run(agent_context)
        n_iters = len(agent_analysis.get("iterations", []))
        print(f"      → {n_iters} iterations, status: {agent_analysis.get('status')}")

        # ── Stage 6: Structured Output Generation ────────────────────
        print("[6/7] Generating structured Turkish output...")
        duration = keyframes[-1]["timestamp"] if keyframes else 0.0
        raw_output = self.output_gen.generate(
            video_id        = video_id,
            duration        = duration,
            n_keyframes     = len(keyframes),
            agent_analysis  = agent_analysis,
            events          = raw_events,
            causal_chain    = causal_chain,
            processing_time = time.time() - t_start,
            entities        = entity_summary,
        )

        # ── Stage 7: Self-Reflective Validation ──────────────────────
        print("[7/7] Self-reflective validation...")
        final_output = self.validator.validate(raw_output)

        # Enforce schema
        validate_output(final_output)

        t_total = time.time() - t_start
        # Update processing time in output
        final_output["meta"]["processing_time_seconds"] = round(t_total, 2)

        print(f"\n{'='*50}")
        print(f" Done in {t_total:.1f}s | "
              f"Risk: {final_output.get('risk',{}).get('level','?')} | "
              f"Validation: {final_output.get('validation',{}).get('status','?')}")
        if self.fast_track.screener:
            self.fast_track.screener.print_stats()
        print(f"{'='*50}\n")

        return final_output