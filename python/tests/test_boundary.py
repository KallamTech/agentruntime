import ast
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "src" / "agentruntime"
ENGINE_TESTS = Path(__file__).resolve().parent
ENGINE_BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks" / "agentruntime"

REQUIRED = {"langchain_core", "pydantic", "tiktoken"}
# Optional: only an adapter needs them, or the module works without them.
OPTIONAL = {
    "adapters/openai_chat.py": {"httpx", "openai", "langchain_openai"},
    "retry.py": {"httpx", "openai"},
    "telemetry.py": {"opentelemetry"},
    "peers/contacts.py": {"cryptography"},
    "peers/identity.py": {"cryptography"},
    "peers/ratchet.py": {"cryptography"},
    "peers/store.py": {"cryptography"},
    "peers/relay.py": {"cryptography", "websockets"},
    "peers/screens.py": {"cryptography"},
    "peers/discovery.py": {"zeroconf"},
    "mcp.py": {"httpx", "httpcore"},
    "speech.py": {"httpx"},
    "search.py": {"httpx", "sqlite_vec"},
    "web.py": {"httpx"},
    "model_search.py": {"httpx"},
    "conformance/__init__.py": {"httpx", "psycopg", "psycopg_pool"},
    "code/wasm.py": {"wasmtime"},
    "draft_kinds.py": {"openpyxl"},
    "chrome.py": {"playwright"},
    "agent.py": {"langchain"},
}
ALLOWED_THIRD_PARTY = REQUIRED | set().union(*OPTIONAL.values())


def _imported_roots(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots += [(node.lineno, alias.name.split(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append((node.lineno, node.module.split(".")[0]))
    return roots


def test_engine_imports_only_stdlib_itself_and_its_dependencies():
    assert (ENGINE / "graph.py").is_file()
    allowed = set(sys.stdlib_module_names) | REQUIRED | {"agentruntime"}
    violations = [
        f"{path.relative_to(ENGINE.parent)}:{lineno} imports {root}"
        for path in sorted(ENGINE.rglob("*.py"))
        for lineno, root in _imported_roots(path)
        if root not in allowed | OPTIONAL.get(str(path.relative_to(ENGINE)), set())
    ]
    assert not violations, "\n".join(violations)


def test_a_turn_runs_without_the_optional_dependencies():
    script = """
import asyncio, sys

class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"openai", "langchain_openai", "opentelemetry"}:
            raise ImportError(name)

sys.meta_path.insert(0, Missing())
from langchain_core.messages import AIMessage, HumanMessage
from agentruntime.graph import create_agent_runtime
from agentruntime.retry import is_openai_transport_error
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore

host = make_host(ScriptedChatModel(responses=[AIMessage(content="done")]), [])
runtime = create_agent_runtime(MemoryThreadStore(), host=host)
config = {"configurable": {"thread_id": "t"}}
values = asyncio.run(runtime.ainvoke({"messages": [HumanMessage(content="hi")]}, config))
assert values["messages"][-1].content == "done"
assert not is_openai_transport_error(RuntimeError())
assert "openai" not in sys.modules and "opentelemetry" not in sys.modules
"""
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ENGINE.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def _violations(root: Path, allowed: set[str]) -> list[str]:
    return [
        f"{path.relative_to(root.parent)}:{lineno} imports {name}"
        for path in sorted(root.rglob("*.py"))
        for lineno, name in _imported_roots(path)
        if name not in allowed
    ]


def test_engine_tests_import_only_the_engine():
    allowed = (
        set(sys.stdlib_module_names)
        | ALLOWED_THIRD_PARTY
        | {"agentruntime", "pytest", "psycopg", "psycopg_pool"}
    )
    violations = _violations(ENGINE_TESTS, allowed | {"benchmarks"})
    assert not violations, "\n".join(violations)


def test_engine_benchmarks_import_only_the_engine():
    allowed = (
        set(sys.stdlib_module_names)
        | ALLOWED_THIRD_PARTY
        | {"agentruntime", "benchmarks", "psycopg_pool"}
    )
    assert (ENGINE_BENCHMARKS / "bench.py").is_file()
    violations = _violations(ENGINE_BENCHMARKS, allowed)
    assert not violations, "\n".join(violations)


def test_boundary_check_catches_a_host_import(tmp_path):
    pkg = tmp_path / "agentruntime"
    pkg.mkdir()
    (pkg / "leak.py").write_text("from myapp.chat import host\nimport os\n")
    assert _violations(pkg, set(sys.stdlib_module_names)) == [
        "agentruntime/leak.py:1 imports myapp"
    ]


def test_every_public_name_resolves():
    import agentruntime

    missing = [name for name in agentruntime.__all__ if getattr(agentruntime, name, None) is None]
    assert not missing
