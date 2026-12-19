"""``stop_job``: stop a background job the agent no longer needs."""

from langchain_core.tools import tool

from agentruntime.jobs import current_jobs
from agentruntime.runtime import step_progress


def create_stop_job_tool():
    @tool
    async def stop_job(job: str) -> str:
        """Stop a background job that is no longer needed, e.g. when the user says
        they don't need it any more. ``job`` is the id it started with. Its result
        will not arrive."""
        jobs = current_jobs()
        if jobs is None or not jobs.drop(job):
            return f"No background job {job} is open."
        step_progress().setdefault("stopped_jobs", []).append(job)
        return f"Stopped background job {job}."

    return stop_job
