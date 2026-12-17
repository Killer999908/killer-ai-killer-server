Jarvis-Readiness Checklist (OpenKiller / K.I.L.L.E.R.)
=====================================================
Status today: feels like about 40-55% of the Jarvis experience.
Not a measured score. Read as "where we are vs. where a full Jarvis feel lives".
Runs on: cloud-first with automatic local Ollama fallback when internet is down.
Voice: TTS today (Killer neural voice + metallic effect), not a full two-way voice agent yet.

Already present (updated 2026-12-16, pass 11)
------------------------------------------
- Cloud-first routing to killer-free, with automatic local model fallback.
- HUD hologram, desktop launcher alpha, HUD chat, voice, Telegram.
- Personal memory that learns from ordinary chat and uses facts later (auto-extract via cloud model).
- Personal memory search (killer_recall, personal_recall, search_memory tool) so the agent can search its own memory.
- On-device context index (context_index module + search_context tool) over text files (md, txt, code).
- Context index improvements: sentence-aware chunking, incremental updates (skip unchanged files).
- Proactive follow-up loop: scheduler now checks calendar events and system health (disk, memory) every 15s and pushes nudges.
- Long study/planning: added 'study' tool that plans searches, gathers results, summarizes, and saves to memory.
- Unified memory search: added 'search_all' tool that searches personal memory, user-remembered facts, and context index together.
- Persona style engine: learns style preferences from user feedback and adapts system prompt.
- Time-based proactive nudges: evening wrap-up and morning greeting.
- Agent coordination: shared state layer for inter-agent communication.
- Voice state controller: tracks voice state (idle/listening/thinking/speaking) with interruption support.
- Email proactive trigger: checks for new emails hourly when Gmail is configured.
- App usage proactive trigger: pushes nudge when screen time exceeds 2 hours.
- Heavy local reasoning model: HEAVY_LOCAL_MODEL env var + _local_model_for_task() for offline complex tasks.
- Local tools: reminders, calendar (Gmail), screen reading, media/brightness, files, power, lock.
- Focused agent for multi-step tool tasks on this machine.
- Simple operations panel and a memory/task/fact manager.
- Cloud and local fallback path wired and tested.

What is missing
---------------
1. Always-on proactive agent that follows up on its own. [PARTIAL]
   Scheduler now checks calendar events, system health (disk, memory), time-based
   nudges (evening wrap-up, morning greeting), and email summaries every 15s.
   Still needed: app usage monitoring.

2. Long study and planning sessions that chain tools and summaries over hours. [PARTIAL]
   Added study_tool with plan-search-summarize-save flow and checkpoint storage.
   Still needed: multi-hour sessions with explicit user review checkpoints and
   comparison across rounds.

3. Memory that fuses short- and long-term facts into one searchable layer. [PARTIAL]
   Profile facts, auto-learned facts, user-remembered facts, context index,
   and unified memory layer are now searchable together via search_all tool.
   Conversation summaries and tool results are now ingested into unified memory
   automatically after each reply.
   Still needed: deeper comparison and multi-step review across sessions.

4. Rich on-device context indexed and recalled by the agent. [PARTIAL]
   Context index now has sentence-aware chunking and incremental updates.
   Still needed: better integration with the agent's reasoning, and auto-indexing.

5. Coordination with other agents through a shared memory layer. [PARTIAL]
   Added agent_coord shared state layer. Still needed: actual device/service hooks.

6. Voice is TTS only, not a full two-way voice agent. [PARTIAL]
   Added voice_state controller with interruption support and state tracking.
   Still needed: actual audio pipeline integration for interruption.

7. No onboard BigBrain heavy reasoning model. [PARTIAL]
   Added HEAVY_LOCAL_MODEL env var and _local_model_for_task() for offline complex tasks.
   Added unified memory layer that combines personal facts, study summaries,
   and context index into one searchable store.
   Conversation summaries and tool results are now ingested into unified memory
   automatically after each reply.
   Heavy reasoning today lives in the cloud. That means it depends on internet,
   key limits, latency, and quota. A fully local heavy reasoning model would
   remove that dependency for the hard thinking parts.
   Still needed: install a heavy model (e.g. deepseek-r1:8b) in Ollama.

8. Persona craft is weak. [PARTIAL]
   Added persona_style module that learns style preferences (detail, tone, humor,
   formality, response length) from user feedback and adapts the system prompt.
   Still needed: long-term style memory and deeper adaptation.

9. Stress and resilience for long, noisy, multi-agent, multi-device, and
   offline/long-running scenarios is still early. Edge cases like retries,
   partial results, stale context, and merging facts from many sources need
   hardening before it feels dependable across real life.

How to close the gap
--------------------
- Add a proactive loop: a background agent that watches calendar, reminders,
  messages, system state, and triggers gentle follow-ups, with your approval rules.
- Add a long-running study loop for multi-step research: plan -> gather -> compare ->
  summarize -> report, with checkpoints and user review.
- Add a unified short/long memory layer: a searchable store for conversations,
  notes, tool results, and facts, with relevance ranking and decay.
- Add on-device context indexing: a local retrieval layer for your notes, docs,
  papers, and code, so the agent can recall your own material.
- Add coordination hooks for home/devices/outside services if wanted, with a
  shared memory and consent model.
- Add interruption handling and richer two-way voice behavior if a full voice feel
  is the goal.
- Consider a local heavy reasoning model for offline hard thinking, or accept cloud
  as the heavy brain and design around its limits.
- Shape the persona into a tuned style engine with learned preferences, not only a
  one-line script.
- Harden retries, stale-context handling, and multiple-source fact merging.

Keep this file beside the project so the gap is visible to the next person working on it.
