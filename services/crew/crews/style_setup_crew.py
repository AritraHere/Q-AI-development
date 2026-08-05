from __future__ import annotations

from crewai import Crew, Process

from ..agents.style_interpreter import create_style_interpreter_agent
from ..tasks.setup_tasks import create_interpret_style_task


def create_style_setup_crew() -> Crew:
    agent = create_style_interpreter_agent()
    return Crew(
        agents=[agent],
        tasks=[create_interpret_style_task(agent)],
        process=Process.sequential,
        verbose=False,
    )


def run_style_setup(stakeholder_name: str, stakeholder_style_description: str):
    result = create_style_setup_crew().kickoff(
        inputs={
            "stakeholder_name": stakeholder_name,
            "stakeholder_style_description": stakeholder_style_description,
        }
    )
    if hasattr(result, "pydantic") and result.pydantic is not None:
        return result.pydantic
    if result.tasks_output:
        last = result.tasks_output[-1]
        if hasattr(last, "pydantic") and last.pydantic is not None:
            return last.pydantic
    return result
