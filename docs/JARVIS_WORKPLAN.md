Jarvis-Readiness Work Plan
==========================
This is the working track for the gap report in docs/JARVIS_READINESS_CHECKLIST.md.

Done so far (2026-12-16, pass 3)
-------------------------
- Cloud-first with automatic local fallback (killer_brain.py)
- Personal memory auto-learn (LLM extraction + regex patterns)
- Personal memory search (killer_recall, personal_recall, search_memory tool)
- On-device context index (context_index module + search_context tool)
- Memory injection into prompt (profile facts + recalled facts)
- Cloud and local fallback wired and tested

Later studies, outside this pass
---------------------------------
- Proactive follow-up loop (calendar / reminders / system state / messages). [PARTIAL: calendar + system health nudges added]
- Long study and planning loops across many steps and hours. [PARTIAL: study tool added]
- Unified short/long memory retrieval store over conversations, notes, tool results, and facts.
- On-device context index improvements (chunking, incremental updates).
- Coordination hooks for home, devices, and outside services with consent.
- Richer two-way voice behavior and interruption handling.
- Optional onboard heavy reasoning model for offline hard thinking.
- Tuned persona style engine with learned user taste.

How to treat this plan
---------------------
- Do not try to close all gaps in one pass.
- Take one gap at a time, finish some of it, then move on.
- Keep changes reviewable and reversible.
- Record what each step adds, and what it does not.
