from agentruntime.citations import SourceCollector
from agentruntime.guidance import Guide, guidance_module, load
from agentruntime.host import ToolRequest


def request() -> ToolRequest:
    return ToolRequest(configurable={}, store=None, sources=SourceCollector(), effort="thinking")


def test_a_guide_is_read_when_it_is_loaded():
    reads = []

    def read() -> str:
        reads.append(1)
        return "The text."

    guides = {"drafting": Guide("How to draft.", read)}
    tools = guidance_module(guides).build(request())
    assert reads == []
    assert load(guides, " drafting ") == "The text."
    assert reads == [1]
    assert [t.name for t in tools] == ["load_guidance"]


def test_no_guides_no_tool():
    assert guidance_module({}).build(request()) == []
