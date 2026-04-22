# Infix — Deterministic State Machine Agent

A conversational agent built around a **finite state machine** that governs all control flow. The LLM provides language understanding (intent detection, entity extraction, response generation) while the state machine enforces deterministic transitions, ensuring predictable and controlled behavior.

---

## How It Works

Every user message flows through a structured pipeline:

```
User Message
     ↓
┌──────────────────────────────────┐
│  1. Intent Detection             │
│     Rule-based keywords → LLM   │
│     Confidence gating            │
├──────────────────────────────────┤
│  2. Entity Extraction            │
│     LLM extraction → validation  │
│     (email regex, platform set)  │
├──────────────────────────────────┤
│  3. State Transition             │
│     Deterministic table lookup   │
│     (state + signal → new state) │
├──────────────────────────────────┤
│  4. Response Routing             │
│     INFO → RAG pipeline          │
│     Collection → LLM prompt      │
│     Fallback → deterministic     │
├──────────────────────────────────┤
│  5. Tool Execution (if ready)    │
│     Guard check → execute        │
└──────────────────────────────────┘
     ↓
  Response
```

---

## State Machine

Eight states connected by an explicit transition table. No implicit transitions exist.

```
IDLE → INFO → HIGH_INTENT_DETECTED → COLLECTING_NAME → COLLECTING_EMAIL
                                                              ↓
                                          COLLECTING_PLATFORM → READY_TO_EXECUTE → COMPLETED
```

- **IDLE**: Default state, handles greetings
- **INFO**: Answers questions via RAG
- **HIGH_INTENT_DETECTED**: User wants to sign up — begins data collection
- **COLLECTING_\***: Sequentially collects name, email, platform
- **READY_TO_EXECUTE**: All fields collected — executes lead capture
- **COMPLETED**: Terminal state — no further transitions

Every transition is a table lookup: `(current_state, signal) → next_state`. If no valid transition exists, the system stays in its current state.

---

## Key Design Decisions

**Deterministic transitions.** The state machine uses a flat transition table with no conditional logic. Given a state and signal, there is exactly one outcome. The LLM informs what signal to derive, but the table dictates what happens.

**Rule-based intent override.** High-intent keywords (e.g., "subscribe", "sign up") bypass the LLM entirely with confidence 1.0. This ensures critical signals are never missed due to LLM uncertainty.

**Confidence gating.** LLM intent classifications below a configurable threshold (default 0.6) are treated as UNKNOWN, preventing low-confidence signals from driving state transitions.

**Entity validation.** Extracted entities pass through strict validation before merging into state — email via regex, platform against an allowed set, name against a blacklist of common non-name tokens. Invalid extractions are silently dropped.

**Guarded tool execution.** The lead capture tool can only execute when: (1) state is READY_TO_EXECUTE, (2) all three fields are present, and (3) the session hasn't already executed. The LLM never calls this tool directly.

**RAG with retrieval enforcement.** If no documents are retrieved for a query, the system returns a deterministic refusal rather than generating an ungrounded response.

**Deterministic fallbacks.** Every LLM call has a try/except that falls back to a hardcoded response per state. If the LLM is unreachable, the system continues functioning as a scripted agent.

---

## Project Structure

```
app/
├── config.py                  # Settings and constants
├── main.py                    # FastAPI routes
├── models/
│   ├── state.py               # AgentState enum, StateObject, CollectedData
│   └── intents.py             # IntentType, IntentResult, ExtractedEntities
├── engine/
│   ├── state_machine.py       # Transition table, derive_signal(), next_state()
│   ├── decision_engine.py     # Pipeline orchestrator
│   └── session_manager.py     # In-memory session store
├── llm/
│   ├── intent_detector.py     # Rule overrides + LLM + confidence gate
│   ├── entity_extractor.py    # LLM extraction + validation + merge
│   └── response_generator.py  # LLM responses + deterministic fallbacks
├── rag/
│   ├── knowledge_base.py      # JSON → chunked Documents
│   ├── retriever.py           # ChromaDB similarity search
│   └── pipeline.py            # RAG generation with retrieval enforcement
└── tools/
    └── lead_capture.py        # Guarded, idempotent tool execution
knowledge/                     # Domain knowledge (JSON)
tests/                         # 6 test suites
```

---

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | Process message through pipeline |
| GET | `/session/{id}` | Inspect session state |
| DELETE | `/session/{id}` | Reset session |
| GET | `/health` | Health check |

### Chat Request/Response

```json
// POST /chat
{"session_id": "user-123", "message": "I want to sign up"}

// Response
{
  "response": "I'd love to help! What's your name?",
  "state": "COLLECTING_NAME",
  "previous_state": "IDLE",
  "collected_data": {"name": null, "email": null, "platform": null},
  "intent": "HIGH_INTENT",
  "confidence": 1.0
}
```

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Set OPENROUTER_API_KEY in .env
uvicorn app.main:app --reload
```

## Tests

```bash
pytest tests/ -v
```

---

## Stack

| Component | Technology |
|---|---|
| Framework | FastAPI |
| LLM | LangChain + OpenRouter |
| Vector Store | ChromaDB |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (local) |
| Validation | Pydantic v2 |
| Testing | pytest + pytest-asyncio |
