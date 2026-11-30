"""LangGraph analysis workflow: typed state, nodes, prompts and the Groq client adapter.

Boundary rules (docs/02 section 8, docs/03 sections 6 and 9):

* The tenant is injected by the server and is immutable for the whole run.
* The LLM never calls tools, writes SQL or names records: customer facts come from deterministic,
  tenant-scoped services; documentation comes from the Day 2 ``RetrievalService``.
* Ticket text, logs and retrieved documents are *untrusted data* inside the prompts.
"""
