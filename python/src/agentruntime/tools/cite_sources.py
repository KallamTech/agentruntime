"""Sources citation tool for the chat agent."""

from typing import Any

from langchain_core.tools import tool

from agentruntime.citations import SourceCollector


def create_sources_tool(source_collector: SourceCollector):
    """Create a tool that explicitly records source citations."""

    @tool
    def cite_sources(sources: list[Any] | dict | None = None) -> str:
        """Record sources for citation in the response.

        Call this to explicitly cite document or web sources.

        Args:
            sources: List of source objects. Each can have:
                - document_id and page_numbers for document sources
                - url and title for web sources
                If no sources to cite, pass an empty list or omit.

        Returns:
            Confirmation message.
        """
        # Handle None (parameter omitted)
        if sources is None:
            return "No sources to record."

        # Some models pass a single source object instead of a list.
        if isinstance(sources, dict):
            if not sources:
                return "No sources to record."
            normalized_sources = [sources]
            ignored = 0
        elif isinstance(sources, list):
            if not sources:
                return "Recorded 0 source citations."
            normalized_sources = [item for item in sources if isinstance(item, dict)]
            ignored = len(sources) - len(normalized_sources)
        else:
            return "Invalid sources payload. Expected a list of source objects."

        if not normalized_sources:
            if ignored:
                return f"Recorded 0 source citations. Ignored {ignored} invalid source entries."
            return "No sources to record."

        before = len(source_collector.get_all())
        source_collector.add_explicit_sources(normalized_sources)
        recorded = len(source_collector.get_all()) - before

        if ignored:
            return (
                f"Recorded {recorded} source citations. "
                f"Ignored {ignored} invalid source entr{'y' if ignored == 1 else 'ies'}."
            )
        return f"Recorded {recorded} source citations."

    id_key = source_collector.fmt.id_key
    if id_key != "document_id":
        cite_sources.description = cite_sources.description.replace("document_id", id_key)

    return cite_sources
