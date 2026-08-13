import os
from datetime import datetime
from bson import ObjectId
from socratic_scribe.database import (
    misconceptions_col,
    strategy_scores_col,
    get_embedding,
    get_db
)

def seed():
    print("Connecting to database...")
    db = get_db()
    
    # Clean existing data for student_123
    print("Cleaning up old mock data for student_123...")
    misconceptions_col.delete_many({"student_id": "student_123"})
    strategy_scores_col.delete_many({"student_id": "student_123"})
    
    print("Generating embedding for mock misconception...")
    embedding = get_embedding("Confusing derivative with standard rate of change instead of instantaneous rate of change")
    
    # 1. Insert Misconception
    misconception_doc = {
        "student_id": "student_123",
        "concept_domain": "Calculus",
        "misconception_label": "Confusing derivative with standard rate of change instead of instantaneous rate of change",
        "evidence_quotes": [
            "I think derivative of x^2 is just the slope between any two points."
        ],
        "embedding": embedding,
        "occurrence_count": 2,
        "last_detected": datetime.utcnow()
    }
    
    res = misconceptions_col.insert_one(misconception_doc)
    misconception_id = res.inserted_id
    print(f"Inserted misconception document with ID: {misconception_id}")
    
    # 2. Insert Strategy Score
    strategy_doc = {
        "student_id": "student_123",
        "misconception_id": misconception_id,
        "pedagogy_strategy": "Counterexample prompting",
        "attempts": 4,
        "successes": 3,
        "outcome_score": 0.75
    }
    
    strategy_scores_col.insert_one(strategy_doc)
    print("Inserted pedagogical strategy score document.")
    print("Seed complete! You are ready to run tests or start the server.")

if __name__ == "__main__":
    seed()
