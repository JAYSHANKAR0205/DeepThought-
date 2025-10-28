import json
import logging
import os
from fastapi import FastAPI, Response  
from pydantic import BaseModel  
from typing import Dict
from collections import deque
# Try to import langchain_ollama; if missing, fall back to mock mode
try:
    from langchain_ollama import OllamaLLM
    HAVE_OLLAMA = True
except Exception:
    OllamaLLM = None
    HAVE_OLLAMA = False

app = FastAPI()
# Use DEBUG to surface LLM call debug logs during development
logging.basicConfig(level=logging.DEBUG)

# ---------- In-memory state ----------
USER_STATES: Dict[str, dict] = {}

# ---------- Models ----------
class ChatRequest(BaseModel):
    user_id: str
    text: str

# ---------- Prompt templates ----------
INPUT_PROMPT = """
You are an Input Parser. Receive a user's raw message and produce a JSON with:
- "intent": short label
- "entities": key values
- "clarity": "clear" or "needs_clarification"
- "clarification_q": if needed a short clarifying question (<=20 words) else ""
User message:
\"\"\"{user_text}\"\"\"
Return only JSON.
"""

STATE_PROMPT = """
You are a state manager. Current saved state: {state_json}
New parsed input: {parsed_json}
Return a merged state JSON with keys: user_id, preferences, history, variables, persist (true/false).
Return only JSON.
"""

PLANNER_PROMPT = """
You are a planner. Given merged state: {merged_state_json}
and parsed input: {parsed_json}
Produce JSON: {{ "steps": [...], "approach":"..." }}
Keep steps 1-5 short.
"""

OUTPUT_PROMPT = """
You are the Output Generator. Use plan: {plan_json}, merged state: {merged_state_json}, and user_text: "{user_text}".
Rules:
1. Tone = {tone}
2. Provide header, 3 outputs, and a one-line usage suggestion.
3. Use Markdown formatting.
4. If planner indicated clarification, ask it instead.
Return only the user-facing text.
"""

# ---------- Ollama LLM call ----------
def call_llm(prompt, model="llama3:latest", temperature=0.6):
    """Call local Ollama model and return the generated text.

    This helper is defensive:
    - Supports the LLM returning a string or a dict-like object.
    - Logs prompt (truncated) and response length for debugging.
    - If environment variable MOCK_LLM=1 is set, returns a deterministic mock reply.
    """
    # Quick mock mode for offline debugging
    if os.getenv("MOCK_LLM") == "1":
        mock = "This is a mock reply (MOCK_LLM=1)."
        logging.debug("MOCK_LLM enabled — returning mock reply")
        return mock

    # If langchain_ollama isn't available, return a helpful mock reply so the API/UI remains functional
    if not HAVE_OLLAMA:
        logging.warning("langchain_ollama not available; returning informational mock reply. Install langchain_ollama or set MOCK_LLM=1 for different behavior.")
        return "(mock) Ollama integration not available — install langchain_ollama or set MOCK_LLM=1 to use a mock reply."

    try:
        llm = OllamaLLM(model="llama3:latest", temperature=temperature)
        response = llm.invoke(prompt)


    except Exception as e:
        logging.exception("Error creating OllamaLLM instance")
        return ""

    # Try multiple call styles depending on the LLM wrapper API
    resp_text = ""
    used_method = None
    try:
        # 1) If the object is directly callable (some wrappers implement __call__)
        if callable(llm):
            used_method = "callable"
            result = llm(prompt)
        # 2) LangChain-style LLMs often have generate() returning LLMResult
        elif hasattr(llm, "generate"):
            used_method = "generate"
            result = llm.generate([prompt])
        # 3) Some LLM wrappers expose predict()
        elif hasattr(llm, "predict"):
            used_method = "predict"
            result = llm.predict(prompt)
        # 4) Some expose a chat() or complete() method
        elif hasattr(llm, "chat"):
            used_method = "chat"
            result = llm.chat(prompt)
        elif hasattr(llm, "complete"):
            used_method = "complete"
            result = llm.complete(prompt)
        elif hasattr(llm, "call"):
            used_method = "call"
            result = llm.call(prompt)
        else:
            # Fallback: try stringifying the object
            logging.warning("OllamaLLM has no known call method; falling back to str()")
            return str(llm)

        # Normalize different result shapes into a text string
        if isinstance(result, str):
            resp_text = result
        elif isinstance(result, dict):
            # Common patterns
            if "message" in result and isinstance(result["message"], dict) and "content" in result["message"]:
                resp_text = result["message"]["content"]
            elif "content" in result:
                resp_text = result["content"]
            else:
                resp_text = json.dumps(result)
        else:
            # LangChain LLMResult: try to extract generations
            try:
                # LLMResult.generations -> List[List[Generation]]
                gens = getattr(result, "generations", None)
                if gens and isinstance(gens, list) and len(gens) > 0 and len(gens[0]) > 0:
                    gen0 = gens[0][0]
                    # Generation may have 'text' or 'content'
                    resp_text = getattr(gen0, "text", None) or getattr(gen0, "content", None) or str(gen0)
                else:
                    # Try common attributes
                    resp_text = getattr(result, "text", None) or getattr(result, "content", None) or str(result)
            except Exception:
                resp_text = str(result)

        resp_text = resp_text.strip() if resp_text else ""
        logging.debug("LLM used method=%s prompt(trunc)=%s", used_method, (prompt[:200] + "...") if len(prompt) > 200 else prompt)
        logging.debug("LLM response length=%d", len(resp_text))
        if not resp_text:
            logging.warning("LLM returned empty response (method=%s)", used_method)
            # Provide a visible fallback so UI and callers always get a non-empty answer
            return "(no response from LLM — check server logs or set MOCK_LLM=1 to use a mock reply)"
        return resp_text
    except Exception:
        logging.exception("Error calling OllamaLLM")
        return ""


# ---------- Helpers ----------
def safe_json_load(s):
    try:
        return json.loads(s)
    except Exception:
        return {}

def load_state(user_id):
    return USER_STATES.get(user_id, {
        "user_id": user_id,
        "preferences": {"tone": "friendly, concise"},
        "history": [],
        "variables": {},
        "persist": False
    })

def save_state(user_id, state):
    USER_STATES[user_id] = state

def append_history(state, entry):
    """Append an entry to state history, keeping last 10 entries."""
    if not isinstance(state, dict):
        logging.error(f"State must be a dict, got {type(state)}")
        return
    
    # Get history list, create new one if doesn't exist
    hist = state.get("history", [])
    if not isinstance(hist, list):
        logging.error(f"History must be a list, got {type(hist)}")
        hist = []
    
    # Add new entry
    try:
        hist.append(entry)
        logging.debug(f"Added entry to history: {entry}")
    except Exception as e:
        logging.error(f"Error appending to history: {e}")
        return
    
    # Keep last 10 entries and update state
    state["history"] = hist[-10:]

# ---------- FastAPI endpoint ----------
@app.post("/chat")
async def chat(req: ChatRequest):
    user_id = req.user_id
    user_text = req.text.strip()

    # Step 1: Input Understanding
    iprompt = INPUT_PROMPT.format(user_text=user_text)
    parsed_text = call_llm(iprompt)
    parsed = safe_json_load(parsed_text) or {
        "intent": "unknown",
        "entities": {},
        "clarity": "clear",
        "clarification_q": ""
    }

    if parsed.get("clarity") == "needs_clarification" and parsed.get("clarification_q"):
        return {"type": "clarify", "question": parsed["clarification_q"]}

    # Step 2: State Tracker
    state = load_state(user_id)
    state_prompt = STATE_PROMPT.format(
        state_json=json.dumps(state), parsed_json=json.dumps(parsed))
    merged_text = call_llm(state_prompt)
    merged_state = safe_json_load(merged_text)
    if not merged_state:
        merged_state = state
        merged_state["variables"].update(parsed.get("entities", {}))
        merged_state["persist"] = True

    # Step 3: Planner
    planner_prompt = PLANNER_PROMPT.format(
        merged_state_json=json.dumps(merged_state),
        parsed_json=json.dumps(parsed)
    )
    plan_text = call_llm(planner_prompt)
    plan = safe_json_load(plan_text) or {"steps": ["generate output"], "approach": "fallback"}

    # Step 4: Output Generator
    tone = merged_state.get("preferences", {}).get("tone", "friendly, concise")
    out_prompt = OUTPUT_PROMPT.format(
        plan_json=json.dumps(plan),
        merged_state_json=json.dumps(merged_state),
        user_text=user_text,
        tone=tone
    )
    final_text = call_llm(out_prompt, temperature=0.7)

    # Save state
    append_history(merged_state, {
        "user_text": user_text,
        "parsed": parsed,
        "plan": plan,
        "output": final_text
    })
    if merged_state.get("persist", True):
        save_state(user_id, merged_state)

    logging.info(f"USER:{user_id} PARSED:{parsed} PLAN:{plan}")

    # Ensure we always return a non-empty string for 'text' so clients/UIs can display an answer
    if not final_text:
        final_text = "(no response generated)"

    return {"type": "response", "text": str(final_text)}


# Small UX endpoints to avoid 404s when visiting the root or requesting favicon
@app.get("/")
async def root():
    return {
        "message": "deepThought_Assignment API",
        "usage": "POST /chat with JSON body {\"user_id\":..., \"text\":...}"
    }


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/ui")
async def ui():
        """Simple web UI to submit a question and see the answer."""
        html = """
        <!doctype html>
        <html>
        <head>
            <meta charset="utf-8" />
            <title>deepThought_Assignment — Chat UI</title>
            <style>
                body{font-family:Arial,Helvetica,sans-serif;max-width:700px;margin:2rem auto;padding:1rem}
                textarea{width:100%;height:100px}
                pre{background:#f6f6f6;padding:1rem}
            </style>
        </head>
        <body>
            <h2>deepThought_Assignment — Chat UI</h2>
            <label>user_id: <input id="user_id" value="test123" /></label>
            <div style="margin-top:.5rem"></div>
            <label>Question:</label>
            <textarea id="text">Hello, how are you?</textarea>
            <div style="margin-top:.5rem"></div>
            <button id="send">Send</button>
            <h3>Response</h3>
            <pre id="out">(no response yet)</pre>

            <script>
                document.getElementById('send').addEventListener('click', async ()=>{
                    const user_id = document.getElementById('user_id').value || 'test';
                    const userText = document.getElementById('text').value || '';
                    document.getElementById('out').textContent = '…waiting';
                    try{
                        const resp = await fetch('/chat',{
                            method: 'POST',
                            headers: {'Content-Type':'application/json'},
                            body: JSON.stringify({user_id, text: userText})
                        });
                        const j = await resp.json();
                        // Prefer to show the user-facing text if available, fall back to full JSON
                        const replyText = (j && j.text) ? j.text : JSON.stringify(j, null, 2);
                        document.getElementById('out').textContent = replyText;
                    }catch(e){
                        document.getElementById('out').textContent = 'Request error: '+e;
                    }
                });
            </script>
        </body>
        </html>
        """
        return Response(content=html, media_type="text/html")