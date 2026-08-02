"""Message notification router for WhatsApp.

Pipeline: load -> media -> context -> retrieval -> LLM -> guardrails -> write.
Entry point is `code/main.py`.
"""
