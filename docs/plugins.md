# Plugins & events

- `fusion_registry` holds fusion strategy names (`rrf`, `combsum`,
  `combmnz`, `borda`). Registering a duplicate name raises instead of
  silently replacing behaviour.
- `PluginRegistry.load_entry_points("rag_retrieval_audit.fusion")` loads
  third-party plugins advertised via packaging entry points.
- `EventBus.subscribe(name, handler)` / `publish(name, **payload)`:
  handlers run in subscription order, `*` receives everything, and a
  failing handler is collected as an error instead of breaking retrieval.

```python
from rag_retrieval_audit import EventBus, FusionConfig, fuse
bus = EventBus()
bus.subscribe("audit.done", lambda e: print(e.payload))
bus.publish("audit.done", queries=10)
hits = fuse([bm25_hits, tfidf_hits], FusionConfig(strategy="combmnz", alpha=0.7))
```
