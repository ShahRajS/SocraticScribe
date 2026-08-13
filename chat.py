import asyncio
import logging
import sys
from datetime import datetime
from google.adk.sessions.session import Session
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk import Runner
from google.adk.events import Event
from google.adk.utils.context_utils import Aclosing
from google.genai import types

from socratic_scribe.config import settings
from socratic_scribe.database import session_state_col, sanitize_for_mongo
from socratic_scribe.agent import get_socratic_agent

# Configure logging (suppress info unless debugging)
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

async def main():
    print("====================================================")
    print("  SocraticScribe - Persistent Socratic AI Tutor CLI ")
    print("====================================================")
    
    student_id = input("Enter Student ID (default: student_123): ").strip()
    if not student_id:
        student_id = "student_123"
        
    session_id = input("Enter Session ID (default: session_cli_01): ").strip()
    if not session_id:
        session_id = "session_cli_01"
        
    print(f"\nInitializing session for {student_id}...")
    
    # 1. Retrieve session checkpoint from MongoDB if exists
    session_doc = session_state_col.find_one({
        "session_id": session_id,
        "student_id": student_id
    })
    
    session_service = InMemorySessionService()
    
    if session_doc:
        print("Resuming existing session memory from MongoDB...")
        session = await session_service.create_session(
            app_name="socratic_scribe",
            user_id=student_id,
            session_id=session_id,
            state=session_doc.get("state")
        )
        # Restore event history
        for event_data in session_doc.get("events", []):
            try:
                event = Event.model_validate(event_data)
                await session_service.append_event(session, event)
            except Exception as ex:
                pass
    else:
        print("Creating brand new tutoring session...")
        session = await session_service.create_session(
            app_name="socratic_scribe",
            user_id=student_id,
            session_id=session_id
        )
        
    # 2. Instantiate Socratic agent and Runner
    agent = get_socratic_agent(student_id)
    runner = Runner(
        agent=agent,
        app_name="socratic_scribe",
        session_service=session_service
    )
    
    print("\nTutor ready! Type your questions below. Type 'exit' to quit.\n")
    
    # Start conversational loop
    while True:
        try:
            utterance = input("Student: ").strip()
            if not utterance:
                continue
            if utterance.lower() in ("exit", "quit"):
                print("\nEnding session. Saving state...")
                break
                
            print("Tutor is thinking...", end="\r")
            
            # Run the agent turn
            agent_texts = []
            new_message = types.Content(
                role="user",
                parts=[types.Part(text=utterance)]
            )
            
            async with Aclosing(
                runner.run_async(
                    user_id=student_id,
                    session_id=session.id,
                    new_message=new_message
                )
            ) as agen:
                async for event in agen:
                    if event.author == "socratic_tutor_agent" and event.content and event.content.parts:
                        text = "".join(part.text for part in event.content.parts if part.text)
                        if text:
                            agent_texts.append(text)
                            
            final_text = "\n".join(agent_texts).strip()
            
            # Clear thinking message and print response
            print(" " * 20, end="\r")
            print(f"Tutor: {final_text}\n")
            
            # Checkpoint updated state to MongoDB Atlas after each turn
            updated_session = await session_service.get_session(
                app_name="socratic_scribe",
                user_id=student_id,
                session_id=session.id
            )
            
            session_state_col.update_one(
                {"session_id": session_id, "student_id": student_id},
                {
                    "$set": sanitize_for_mongo({
                        "session_id": session_id,
                        "student_id": student_id,
                        "state": updated_session.state,
                        "events": [e.model_dump(mode="json") for e in updated_session.events],
                        "last_update_time": datetime.utcnow()
                    })
                },
                upsert=True
            )
            
        except KeyboardInterrupt:
            print("\nInterrupt received. Ending session...")
            break
        except Exception as e:
            print(f"\nError: {e}\n")
            
    await runner.close()
    print("Session state saved. Goodbye!")

if __name__ == "__main__":
    asyncio.run(main())
