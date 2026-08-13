import logging
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import os
from pydantic import BaseModel
from google.adk.sessions.session import Session
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk import Runner
from google.adk.events import Event
from google.adk.utils.context_utils import Aclosing
from google.genai import types

from socratic_scribe.config import settings
from socratic_scribe.database import session_state_col, sanitize_for_mongo
from socratic_scribe.agent import get_socratic_agent

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="SocraticScribe Voice Bridge Server")

# Resolve index.html absolute path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
INDEX_PATH = os.path.join(PARENT_DIR, "index.html")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    try:
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"<h3>index.html not found at {INDEX_PATH}: {e}</h3>"

class VoiceStepRequest(BaseModel):
    student_id: str
    session_id: str
    utterance: str

class VoiceStepResponse(BaseModel):
    result: str

@app.post("/v1/voice/step", response_model=VoiceStepResponse)
async def voice_step(request: VoiceStepRequest):
    logger.info(f"Received voice step request for student: {request.student_id}, session: {request.session_id}")
    
    try:
        # 1. Retrieve session checkpoint from MongoDB
        session_doc = session_state_col.find_one({
            "session_id": request.session_id,
            "student_id": request.student_id
        })
        
        # 2. Recreate the ADK Session using InMemorySessionService
        session_service = InMemorySessionService()
        
        if session_doc:
            logger.info(f"Resuming existing session: {request.session_id}")
            # Reconstruct the session with the saved state
            session = await session_service.create_session(
                app_name="socratic_scribe",
                user_id=request.student_id,
                session_id=request.session_id,
                state=session_doc.get("state")
            )
            # Reconstruct and append the events history
            for event_data in session_doc.get("events", []):
                try:
                    event = Event.model_validate(event_data)
                    await session_service.append_event(session, event)
                except Exception as ex:
                    logger.error(f"Failed to restore event from database: {ex}")
        else:
            logger.info(f"Creating new session: {request.session_id}")
            # Create a brand new session
            session = await session_service.create_session(
                app_name="socratic_scribe",
                user_id=request.student_id,
                session_id=request.session_id
            )
            
        # 3. Instantiate Socratic agent with the customized system prompt
        agent = get_socratic_agent(request.student_id)
        
        # 4. Initialize the ADK Runner
        runner = Runner(
            agent=agent,
            app_name="socratic_scribe",
            session_service=session_service
        )
        
        # 5. Run the user's turn asynchronously and collect the response events
        agent_texts = []
        new_message = types.Content(
            role="user",
            parts=[types.Part(text=request.utterance)]
        )
        
        async with Aclosing(
            runner.run_async(
                user_id=request.student_id,
                session_id=session.id,
                new_message=new_message
            )
        ) as agen:
            async for event in agen:
                # Capture text parts from agent's response events
                if event.author == "socratic_tutor_agent" and event.content and event.content.parts:
                    text = "".join(part.text for part in event.content.parts if part.text)
                    if text:
                        agent_texts.append(text)
                        
        final_text = "\n".join(agent_texts).strip()
        logger.info(f"Agent response: {final_text}")
        
        # 6. Save updated session state and event trajectory back to MongoDB
        updated_session = await session_service.get_session(
            app_name="socratic_scribe",
            user_id=request.student_id,
            session_id=session.id
        )
        
        session_state_col.update_one(
            {"session_id": request.session_id, "student_id": request.student_id},
            {
                "$set": sanitize_for_mongo({
                    "session_id": request.session_id,
                    "student_id": request.student_id,
                    "state": updated_session.state,
                    "events": [e.model_dump(mode="json") for e in updated_session.events],
                    "last_update_time": datetime.utcnow()
                })
            },
            upsert=True
        )
        logger.info("Session state checkpointed successfully to MongoDB.")
        
        # Clean up runner resources
        await runner.close()
        
        return VoiceStepResponse(result=final_text)
        
    except Exception as e:
        logger.exception(f"Error processing voice step: {e}")
        raise HTTPException(status_code=500, detail=str(e))
