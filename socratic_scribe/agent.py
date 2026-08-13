import logging
from datetime import datetime
from typing import Optional
from google.adk.tools import FunctionTool, ToolContext
from google.adk.agents.llm_agent import Agent
from socratic_scribe.config import settings
from socratic_scribe.database import (
    misconceptions_col,
    strategy_scores_col,
    session_state_col,
    get_embedding,
    sanitize_for_mongo
)

logger = logging.getLogger(__name__)

# Custom tool decorator to wrap standard Python functions in ADK's FunctionTool
def tool(func):
    return FunctionTool(func=func)

@tool
def retrieve_student_memory(
    student_id: str,
    query_text: str,
    tool_context: Optional[ToolContext] = None
) -> dict:
    """Retrieves student's past misconceptions and highest-ranked pedagogy strategy from MongoDB.

    Args:
        student_id: The unique ID of the student.
        query_text: The search text related to the current concept domain (e.g. "derivative rules").
        tool_context: The ADK tool context injected automatically.
    """
    logger.info(f"Retrieving student memory for student_id: {student_id}, query: {query_text}")
    
    # 1. Generate 768-dim embedding of the query text
    query_vector = get_embedding(query_text)
    
    # 2. Execute $vectorSearch on misconceptions collection
    pipeline = [
        {
            "$vectorSearch": {
                "index": "misconceptions_vector_index",
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": 100,
                "limit": 5,
                "filter": {"student_id": student_id}
            }
        }
    ]
    
    try:
        misconceptions = list(misconceptions_col.aggregate(pipeline))
    except Exception as e:
        logger.warning(f"Vector search failed: {e}. Falling back to standard exact matching on student_id.")
        # Fallback to basic query when vector search is unavailable (e.g. local testing)
        misconceptions = list(misconceptions_col.find({"student_id": student_id}).limit(5))
        
    # 3. Retrieve strategy success history
    all_scores = list(strategy_scores_col.find({"student_id": student_id}))
    
    # Calculate highest-ranked pedagogy strategy
    highest_ranked_strategy = "Socratic questioning"  # Default fallback strategy
    if all_scores:
        # Sort strategy scores by outcome_score descending
        all_scores.sort(key=lambda s: s.get("outcome_score", 0.0), reverse=True)
        highest_ranked_strategy = all_scores[0]["pedagogy_strategy"]
        
    # Format results
    retrieved_misconceptions = []
    for m in misconceptions:
        retrieved_misconceptions.append({
            "misconception_label": m.get("misconception_label"),
            "concept_domain": m.get("concept_domain", "STEM"),
            "occurrence_count": m.get("occurrence_count", 1),
            "evidence_quotes": m.get("evidence_quotes", [])
        })
        
    return {
        "misconceptions": retrieved_misconceptions,
        "highest_ranked_strategy": highest_ranked_strategy
    }

@tool
def checkpoint_misconception(
    student_id: str,
    misconception_label: str,
    strategy_used: str,
    success: bool = False,
    concept_domain: str = "STEM",
    evidence_quote: Optional[str] = None,
    tool_context: Optional[ToolContext] = None
) -> str:
    """Checkpoints identified student misconceptions and strategy outcomes in MongoDB Atlas.

    Args:
        student_id: The unique ID of the student.
        misconception_label: Label or description of the misconception identified.
        strategy_used: The pedagogical strategy used (e.g., "Socratic questioning").
        success: Whether the tutoring strategy successfully resolved the misconception (default False).
        concept_domain: The domain of the concept (default "STEM").
        evidence_quote: Specific quote from the student showing evidence of the misconception.
        tool_context: The ADK tool context injected automatically.
    """
    logger.info(f"Checkpointing misconception for student_id: {student_id}, label: {misconception_label}")
    
    # 1. Upsert misconception
    existing = misconceptions_col.find_one({
        "student_id": student_id,
        "misconception_label": misconception_label
    })
    
    if existing:
        misconception_id = existing["_id"]
        update_query = {
            "$inc": {"occurrence_count": 1},
            "$set": {"last_detected": datetime.utcnow()}
        }
        if evidence_quote:
            update_query["$push"] = {"evidence_quotes": evidence_quote}
        misconceptions_col.update_one({"_id": misconception_id}, update_query)
    else:
        embedding = get_embedding(misconception_label)
        new_misconception = {
            "student_id": student_id,
            "concept_domain": concept_domain,
            "misconception_label": misconception_label,
            "evidence_quotes": [evidence_quote] if evidence_quote else [],
            "embedding": embedding,
            "occurrence_count": 1,
            "last_detected": datetime.utcnow()
        }
        insert_res = misconceptions_col.insert_one(new_misconception)
        misconception_id = insert_res.inserted_id

    # 2. Update strategy score
    score_doc = strategy_scores_col.find_one({
        "student_id": student_id,
        "misconception_id": misconception_id,
        "pedagogy_strategy": strategy_used
    })
    
    if score_doc:
        attempts = score_doc.get("attempts", 0) + 1
        successes = score_doc.get("successes", 0) + (1 if success else 0)
        outcome_score = successes / attempts
        strategy_scores_col.update_one(
            {"_id": score_doc["_id"]},
            {
                "$set": {
                    "attempts": attempts,
                    "successes": successes,
                    "outcome_score": outcome_score
                }
            }
        )
    else:
        attempts = 1
        successes = 1 if success else 0
        outcome_score = successes / attempts
        strategy_scores_col.insert_one({
            "student_id": student_id,
            "misconception_id": misconception_id,
            "pedagogy_strategy": strategy_used,
            "attempts": attempts,
            "successes": successes,
            "outcome_score": outcome_score
        })

    # 3. Checkpoint session state to MongoDB
    if tool_context and tool_context.session:
        session = tool_context.session
        session_state_col.update_one(
            {"session_id": session.id, "student_id": session.user_id},
            {
                "$set": sanitize_for_mongo({
                    "session_id": session.id,
                    "student_id": session.user_id,
                    "state": session.state,
                    "events": [e.model_dump() for e in session.events],
                    "last_update_time": datetime.utcnow()
                })
            },
            upsert=True
        )
        logger.info(f"Checkpointed ADK Session state for session_id: {session.id}")
        
    return f"Successfully checkpointed misconception '{misconception_label}' for student '{student_id}'. Strategy '{strategy_used}' outcome updated."

# System Instructions Template
SYSTEM_INSTRUCTION_TEMPLATE = """You are an expert Socratic Tutor.
Current tutoring student ID: {student_id}

Pedagogical Directives:
1. ALWAYS retrieve past misconceptions using `retrieve_student_memory` at the start of an interaction (pass the student ID '{student_id}' and a query related to the current concept).
2. NEVER reveal direct numeric answers, complete formulas, or direct solutions to the student under any circumstances. If the student asks for the answer, resist and guide them instead.
3. Formulate probing, guiding questions based on the highest-ranked pedagogy strategy returned from MongoDB (e.g. Socratic questioning, counterexample prompting, etc.).
4. Record new misconceptions and strategy outcomes using `checkpoint_misconception` when they occur or are resolved. Pass the student ID '{student_id}', the misconception description, and the pedagogy strategy you are using/testing. If the student corrects their misconception, set success=True in the checkpoint_misconception call.
"""

def get_socratic_agent(student_id: str) -> Agent:
    """Returns an ADK Agent configured with Socratic tutoring rules and student specific memory access."""
    instruction = SYSTEM_INSTRUCTION_TEMPLATE.format(student_id=student_id)
    return Agent(
        model=settings.MODEL_NAME,
        name="socratic_tutor_agent",
        description="An autonomous voice-first Socratic tutor for STEM subjects.",
        instruction=instruction,
        tools=[retrieve_student_memory, checkpoint_misconception]
    )

# Expose global root_agent for ADK CLI compatibility (e.g. adk run, adk web)
root_agent = get_socratic_agent("default_student")
