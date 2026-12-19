import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime.citations import SourceCollector
from agentruntime.code import EXITED, TIMEOUT, CodeResult
from agentruntime.code.toolmaker import (
    INPUT_FILE,
    MAKE_CAPABILITY,
    MAKE_TOOL,
    MadeCapability,
    MadeTool,
    input_of,
    kept,
    toolmaker_module,
)
from agentruntime.code.wasm import WasmSandbox
from agentruntime.graph import create_agent_runtime
from agentruntime.guidance import Guide
from agentruntime.host import ToolRequest
from agentruntime.modules import ModularTools
from agentruntime.runner import pending_interrupt
from agentruntime.runtime import Resume
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore

CONFIG = {"configurable": {"thread_id": "t1"}}
ADD = "const { a, b } = JSON.parse(input.text('input.json')); console.log(a + b);"
ADDER = MadeTool("add_up", "Adds a and b.", "javascript", ADD)


class Shelf:
    def __init__(self, *tools):
        self.tools = list(tools)

    def list(self, configurable):
        return list(self.tools)

    async def save(self, configurable, made):
        self.tools = [t for t in self.tools if t.name != made.name] + [made]


class Capabilities(Shelf):
    pass


class FakeSandbox:
    """Adds ``a`` and ``b`` from the input, or returns ``outcome``."""

    def __init__(self, outcome=None):
        self.inputs = []
        self.outcome = outcome

    async def run(self, language, code, limits, files=None):
        text = files[INPUT_FILE].decode()
        self.inputs.append(text)
        if self.outcome:
            return self.outcome
        data = json.loads(text)
        return CodeResult(EXITED, 0, f"{data['a'] + data['b']}\n")


def call(tool, call_id, **args):
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": call_id}])


def make(call_id="m1", **over):
    args = {
        "name": "add_up",
        "description": "Adds a and b.",
        "language": "javascript",
        "code": ADD,
        "example": '{"a": 2, "b": 3}',
        **over,
    }
    return call(MAKE_TOOL, call_id, **args)


async def drive(responses, shelf, sandbox, **options):
    module = toolmaker_module(sandbox, shelf, **options)
    host = make_host(ScriptedChatModel(responses=responses), ModularTools([module]))
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    await runtime.ainvoke({"messages": [HumanMessage(content="make me an adder")]}, CONFIG)
    return runtime


async def results(runtime):
    state = await runtime.aget_state(CONFIG)
    return [m.content for m in state.values["messages"] if isinstance(m, ToolMessage)]


def request():
    return ToolRequest(configurable={}, store=None, sources=SourceCollector(), effort="thinking")


async def test_tries_asks_keeps_and_offers_the_tool_in_the_same_run():
    shelf, sandbox = Shelf(), FakeSandbox()
    runtime = await drive(
        [make(), call("add_up", "u1", input='{"a": 40, "b": 2}'), AIMessage(content="42.")],
        shelf,
        sandbox,
    )
    pause = await pending_interrupt(runtime, CONFIG)
    assert pause == {
        "type": "tool_approval",
        "prompt": 'Keep the tool "add_up"?',
        "tool": {
            "name": "add_up",
            "description": "Adds a and b.",
            "language": "javascript",
            "code": ADD,
        },
        "example": '{"a":2,"b":3}',
        "output": "5",
    }
    assert shelf.tools == []

    await runtime.ainvoke(Resume({"accepted": True}), CONFIG)
    assert shelf.tools == [ADDER]
    assert await results(runtime) == [
        "Made the tool add_up; it is ready to use now. Its trial printed:\n5",
        "42",
    ]
    assert sandbox.inputs == ['{"a":2,"b":3}', '{"a":2,"b":3}', '{"a":40,"b":2}']


@pytest.mark.parametrize(
    "reply, said",
    [
        ({"accepted": False, "notes": " call it sum "}, "Not kept. The owner said: call it sum"),
        ("no thanks", "Not kept. The owner said: no thanks"),
        (None, "Not kept: the owner declined."),
    ],
)
async def test_keeps_nothing_the_owner_declines(reply, said):
    shelf = Shelf()
    runtime = await drive([make(), AIMessage(content="Fine.")], shelf, FakeSandbox())
    await runtime.ainvoke(Resume(reply), CONFIG)
    assert shelf.tools == []
    assert await results(runtime) == [said]


async def test_without_approval_keeps_at_once_and_replaces_by_name():
    shelf = Shelf(MadeTool("add_up", "old", "python", "print(0)"))
    runtime = await drive(
        [make(), AIMessage(content="Done.")], shelf, FakeSandbox(), approve=False, max_tools=1
    )
    assert await pending_interrupt(runtime, CONFIG) is None
    assert shelf.tools == [ADDER]


@pytest.mark.parametrize(
    "args, error",
    [
        ({"name": "Add Up"}, 'The name "Add Up" is not allowed'),
        ({"name": MAKE_TOOL}, "There is already a tool called make_tool."),
        ({"name": "calc"}, "There is already a tool called calc."),
        ({"description": " "}, "Describe what the tool does in 1 to 500 characters."),
        ({"example": "[1]"}, "The input must be a JSON object."),
        ({"example": "{"}, "The input must be a JSON object."),
        ({"example": '{"a": NaN}'}, "The input must be a JSON object."),
        ({"language": "ruby"}, "Unknown language ruby."),
        ({"code": " "}, "The code is empty."),
        ({"name": "another"}, "You have made 1 tools; the limit is 1."),
    ],
)
async def test_refuses_bad_calls(args, error):
    shelf = Shelf(MadeTool("old_one", "x", "javascript", "1"))
    runtime = await drive(
        [make(**args), AIMessage(content="Sorry.")],
        shelf,
        FakeSandbox(),
        reserved=["calc"],
        max_tools=1,
    )
    assert error in (await results(runtime))[0]
    assert [t.name for t in shelf.tools] == ["old_one"]


async def test_a_trial_that_fails_keeps_nothing():
    shelf = Shelf()
    sandbox = FakeSandbox(CodeResult(TIMEOUT, None, ""))
    runtime = await drive([make(), AIMessage(content="It hung.")], shelf, sandbox)
    assert (await results(runtime))[0] == (
        "The tool was not made: its trial on the example did not end normally.\n"
        "[timed out after 10 s and was stopped]"
    )
    assert shelf.tools == []


async def test_offers_only_the_made_tools_it_can_run():
    shelf = Shelf(
        MadeTool("add_up", "Adds.", "javascript", ADD),
        MadeTool("rubyist", "x", "ruby", "1"),
        MadeTool("BAD", "x", "javascript", "1"),
        MadeTool("calc", "x", "javascript", "1"),
    )
    module = toolmaker_module(FakeSandbox(), shelf, languages=["javascript"], reserved=["calc"])
    tools = await module.build(request())
    assert [t.name for t in tools] == [MAKE_TOOL, "add_up"]
    assert tools[1].description == (
        "Adds.\n\n(A tool you made with make_tool. Give its input as a JSON object.)"
    )
    assert module.labels[MAKE_TOOL]({"name": "add_up"}) == "Making a tool: add_up"
    assert module.labels[MAKE_TOOL]({}) == "Making a tool: "
    assert module.labels["load_guidance"]({}) == "Following a guide"


async def test_a_made_tool_takes_its_input_as_an_object_or_its_text():
    runtime = await drive(
        [
            make(example={"a": 1, "b": 1}),
            call("add_up", "u1", input={"a": 3, "b": 4}),
            call("add_up", "u2", input="five"),
            AIMessage(content="7."),
        ],
        Shelf(),
        FakeSandbox(),
        approve=False,
    )
    assert (await results(runtime))[1:] == [
        "7",
        "Error executing add_up: The input must be a JSON object.",
    ]


def test_input_is_written_as_javascript_writes_it():
    assert input_of('{"b": 2.0, "a": [1.5, 1e300], "10": 1, "2": true, "02": null}') == (
        '{"2":true,"10":1,"b":2,"a":[1.5,1e+300],"02":null}'
    )
    assert input_of({"t": "é"}) == '{"t":"é"}'


def test_only_true_or_accepted_keeps():
    assert kept(True) == (True, "")
    assert kept({"accepted": True, "notes": 3}) == (True, "")
    assert kept({"accepted": "yes"}) == (False, "")
    assert kept(1) == (False, "")


CHECK = MadeCapability(
    "check_supplier_price",
    "When the owner asks whether a supplier's price is fair.",
    "1. Search the web for the product's market price.\n2. Add up with add_up.",
    ["web_search", "add_up"],
)
HOUSE = {"house_style": Guide("Writing letters.", "Sign as the bakery.")}


def make_capability(call_id="c1", **over):
    args = {
        "name": CHECK.name,
        "description": CHECK.description,
        "instructions": CHECK.instructions,
        "tools": CHECK.tools,
        **over,
    }
    return call(MAKE_CAPABILITY, call_id, **args)


async def test_asks_keeps_and_serves_a_capability():
    capabilities = Capabilities()
    runtime = await drive(
        [
            make_capability(),
            call("load_guidance", "g1", name="check_supplier_price"),
            AIMessage(content="Ready."),
        ],
        Shelf(ADDER),
        FakeSandbox(),
        capabilities=capabilities,
        reserved=["web_search"],
    )
    assert await pending_interrupt(runtime, CONFIG) == {
        "type": "capability_approval",
        "prompt": 'Keep the capability "check_supplier_price"?',
        "capability": {
            "name": CHECK.name,
            "description": CHECK.description,
            "instructions": CHECK.instructions,
            "tools": CHECK.tools,
        },
    }
    await runtime.ainvoke(Resume(True), CONFIG)
    assert capabilities.tools == [CHECK]
    assert await results(runtime) == [
        "Made the capability check_supplier_price. When a job matches it, load it with "
        "load_guidance and follow it.",
        f"{CHECK.instructions}\n\nTools this uses: web_search, add_up.",
    ]


async def test_a_declined_capability_is_not_kept():
    capabilities = Capabilities()
    runtime = await drive(
        [make_capability(), AIMessage(content="Ok.")],
        Shelf(ADDER),
        FakeSandbox(),
        capabilities=capabilities,
        reserved=["web_search"],
    )
    await runtime.ainvoke(Resume({"accepted": False, "notes": "not now"}), CONFIG)
    assert capabilities.tools == []
    assert await results(runtime) == ["Not kept. The owner said: not now"]


@pytest.mark.parametrize(
    "args, said",
    [
        ({"tools": ["web_search", "fly"]}, "You have no tool called fly. Make it first"),
        ({"tools": [f"t{i}" for i in range(13)]}, "A capability may use at most 12 tools."),
        ({"name": "Check"}, 'The name "Check" is not allowed'),
        ({"name": "house_style"}, "There is already a guide called house_style."),
        ({"description": " "}, "Say when the capability applies"),
        ({"instructions": "x" * 4001}, "Write the instructions in 1 to 4000 characters."),
        ({"name": "another_one"}, "You have made 1 capabilities; the limit is 1."),
    ],
)
async def test_refuses_bad_capabilities(args, said):
    capabilities = Capabilities(CHECK)
    runtime = await drive(
        [make_capability(**args), AIMessage(content="Hm.")],
        Shelf(ADDER),
        FakeSandbox(),
        capabilities=capabilities,
        reserved=["web_search"],
        max_capabilities=1,
        guides=HOUSE,
    )
    assert said in (await results(runtime))[0]
    assert capabilities.tools == [CHECK]


async def test_serves_guides_and_capabilities_from_one_load_guidance():
    capabilities = Capabilities(CHECK, MadeCapability("house_style", "x", "y"))
    module = toolmaker_module(FakeSandbox(), Shelf(), capabilities=capabilities, guides=HOUSE)
    tools = await module.build(request())
    assert [t.name for t in tools] == ["make_tool", "make_capability", "load_guidance"]
    assert "- check_supplier_price: When the owner asks" in tools[2].description
    assert "- house_style: Writing letters." in tools[2].description
    assert await tools[2].ainvoke({"name": "house_style"}) == "Sign as the bakery."

    bare = await toolmaker_module(FakeSandbox(), Shelf()).build(request())
    assert [t.name for t in bare] == ["make_tool"]

    shelf = Shelf(ADDER, MadeTool("load_guidance", "x", "javascript", "1"))
    given = toolmaker_module(FakeSandbox(), shelf, capabilities=capabilities, making=False)
    assert [t.name for t in await given.build(request())] == ["add_up", "load_guidance"]
    assert toolmaker_module(FakeSandbox(), shelf, approve=False).policy.pausing == frozenset()


async def test_no_load_guidance_without_guides():
    module = toolmaker_module(FakeSandbox(), Shelf(), capabilities=Capabilities(), making=False)
    assert await module.build(request()) == []


wasm = WasmSandbox()


@pytest.mark.skipif(not wasm.available(), reason="interpreters not fetched")
async def test_a_made_tool_runs_for_real_in_the_sandbox():
    code = "import json\nd = json.load(open('/input/input.json'))\nprint(d['a'] * d['b'])"
    runtime = await drive(
        [
            make(),
            call("add_up", "u1", input='{"a": 40, "b": 2}'),
            make("m2", name="py_mul", language="python", code=code),
            call("py_mul", "u2", input={"a": 6, "b": 7}),
            AIMessage(content="Done."),
        ],
        Shelf(),
        wasm,
        approve=False,
    )
    assert await results(runtime) == [
        "Made the tool add_up; it is ready to use now. Its trial printed:\n5",
        "42",
        "Made the tool py_mul; it is ready to use now. Its trial printed:\n6",
        "42",
    ]
