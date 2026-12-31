---
trigger: always_on
---

## Project Directives — Memory Fabric

Hand-curated development guidelines shared by every AI agent working on this repo.
Source of truth: the `role: steering` section files in `.ai-memory/`. Edit those
files (review via MR), then run `ai-memory sync-agents` — never edit this
generated copy in place.

<!-- directive: framework-rules -->
# Framework Rules

Hand-curated steering section, always loaded into context (never evicted by the token budget). Keep this file short and universally applicable. Granular rule records belong in `memory-store/rules/`.

<!-- directive: ubiquitous-language -->
# Ubiquitous Language

Hand-curated steering section, always loaded into context (never evicted by the token budget). Keep entries short: `term — meaning`. Granular term histories belong in `memory-store/ubiquitous-language/`.
