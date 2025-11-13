from pydantic import BaseModel, Field

class EvaluationMetrics(BaseModel):
    """Define the qualitative and quantitative metrics for the model to judge"""
    theoretical_foundation: int =  Field(description="Does the response present relevant and well-explained conceptual or theoretical bases?", le=10, ge=1)    
    comprehension: int =  Field(description="Does the model demonstrate accurate comprehension of the seminar's content and objective?", le=10, ge=1)    
    coherence: int = Field(description="Is the response well-organized, logical and easy to follow?", le=10, ge=1)
    analytical_depth: int = Field(description="Does it go beyond surface-level description, showing reflection or conceptual integration?", le=10, ge=1)
    qualitative_justification: str =  Field(description="Brief qualitative justification (4-8 sentences) describing the strengths and weaknesses of the response.")    



