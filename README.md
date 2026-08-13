# SocraticScribe

An autonomous, voice-first Socratic AI tutor built with Google ADK, MongoDB Atlas persistent memory, and ElevenLabs Conversational AI.

SocraticScribe tracks longitudinal misconceptions, student reasoning patterns, and pedagogical strategy outcome scores across sessions in MongoDB Atlas.

---

## Architecture

1. **Google ADK (`google-adk`)**: Framework for the autonomous Socratic tutor agent (`gemini-2.5-pro`).
2. **MongoDB Atlas**:
   * `misconceptions` (Vector-indexed collection using `text-embedding-004`).
   * `strategy_scores` (Pedagogical strategy attempts, successes, and outcome scores).
   * `session_state` (Re-loadable session turn checkpoints).
3. **FastAPI**: Provides a webhook bridge `/v1/voice/step` that processes ElevenLabs Conversational AI WebSocket/webhook tool calls.

---

## Database Configuration

### Collections
1. `misconceptions`
2. `strategy_scores`
3. `session_state`

### Vector Search Index Setup in MongoDB Atlas
Configure a Vector Search Index on the `misconceptions` collection with the following settings:
* **Index Name**: `misconceptions_vector_index`
* **JSON Definition**:
```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 768,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "student_id"
    }
  ]
}
```

---

## Setup & Installation

1. **Clone project & install dependencies**:
   ```bash
   # Standard install:
   pip install pymongo fastapi uvicorn deepeval pytest pytest-asyncio google-adk google-genai python-dotenv
   
   # For Groq / LiteLLM support:
   pip install litellm
   ```

2. **Configure environment variables**:
   Create a `.env` file from the template:
   ```bash
   cp .env.example .env
   ```
   * **For Gemini (Default)**: Fill in `GEMINI_API_KEY` and `MONGODB_URI`.
   * **For Groq**: Fill in `GROQ_API_KEY` (with your Groq key), `MODEL_NAME=groq/llama3-70b-8192` (or another Groq model), and `MONGODB_URI`. You also need a `GEMINI_API_KEY` or mock credentials for generating misconceptions embeddings in `database.py`.

---

## Running SocraticScribe

### Run FastAPI server locally:
```bash
uvicorn socratic_scribe.server:app --host 0.0.0.0 --port 8000
```

### Running ADK CLI directly:
You can also run the agent in the command line using ADK:
```bash
adk run socratic_scribe
```

---

## Testing

To run the automated pytest suite (which includes Socratic restraint evaluation using DeepEval):
```bash
PYTHONPATH=. pytest socratic_scribe/tests/ -v
```
