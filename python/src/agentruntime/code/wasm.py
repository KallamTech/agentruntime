"""``WasmSandbox``: the built-in sandbox (SPEC §24.2), on wasmtime.

A run is one fresh instance of a pinned interpreter build. Its only imports are
the calls in :mod:`agentruntime.code.wasi`, so it has no filesystem, network,
environment or process to reach, and nothing it does outlives it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Mapping

import wasmtime

from agentruntime.code import CRASHED, EXITED, TIMEOUT, CodeLimits, CodeResult, utf8
from agentruntime.code.artifacts import (
    PYTHON,
    QUICKJS,
    Artifact,
    ArtifactError,
    default_dir,
    load,
    script,
    unpacked,
)
from agentruntime.code.wasi import WASI_MODULE, DeadlinePassed, ProcExit, Wasi, tree

log = logging.getLogger(__name__)

TICK_SECONDS = 0.05
# A run's thread gets a stack of its own size, so the guest's stack limit is the
# same on every platform and always inside it.
THREAD_STACK_BYTES = 8 << 20
WASM_STACK_BYTES = 2 << 20
MAX_TABLE_ELEMENTS = 1 << 20
PYTHON_ARGS = ("python", "-I", "-u", "-B", "-")
INPUT_DIR = "input"
# The stack limit is QuickJS's own, in KiB: reached before any host's, so runaway
# recursion is the same catchable error everywhere.
QUICKJS_ARGS = ("qjs", "--std", "--stack-size", "512", "-e")


# Python colours its tracebacks for a terminal unless told not to.
PYTHON_ENVIRONMENT = ("NO_COLOR=1",)


def guest(language: str, code: str) -> tuple[Artifact, list[bytes], list[bytes], bytes]:
    """The interpreter, its arguments, its environment and its stdin for one program."""
    if language == "python":
        return (
            PYTHON,
            [arg.encode() for arg in PYTHON_ARGS],
            [entry.encode() for entry in PYTHON_ENVIRONMENT],
            utf8(code),
        )
    prelude = script("prelude.js")
    if language == "typescript":
        prelude = script("ts_strip.js") + "\n" + prelude
    elif language != "javascript":
        raise ValueError(f"Unknown language {language}.")
    return QUICKJS, [*(arg.encode() for arg in QUICKJS_ARGS), prelude.encode()], [], utf8(code)


def check_module(module: wasmtime.Module, artifact: Artifact) -> None:
    """A guest may import the WASI functions and nothing else."""
    for item in module.imports:
        if item.module != WASI_MODULE or not isinstance(item.type, wasmtime.FuncType):
            raise ArtifactError(f"{artifact.file} imports {item.module}.{item.name}")
    exports = {item.name: item.type for item in module.exports}
    memory = exports.get("memory")
    if not isinstance(memory, wasmtime.MemoryType) or not isinstance(
        exports.get("_start"), wasmtime.FuncType
    ):
        raise ArtifactError(f"{artifact.file} does not export memory and _start")
    if memory.is_64 or memory.is_shared:
        raise ArtifactError(f"{artifact.file}: unsupported memory declaration")


class _Memory:
    def __init__(self, caller: wasmtime.Caller):
        self._memory = caller["memory"]
        self._caller = caller

    def read(self, pointer: int, length: int) -> bytes:
        if pointer + length > self._memory.data_len(self._caller):
            raise IndexError("read outside the guest's memory")
        return bytes(self._memory.read(self._caller, pointer, pointer + length))

    def write(self, pointer: int, data: bytes) -> None:
        if pointer + len(data) > self._memory.data_len(self._caller):
            raise IndexError("write outside the guest's memory")
        if data:
            self._memory.write(self._caller, data, pointer)


class _Ticker:
    """Moves the engine's epoch on while any run is going, so deadlines pass.

    The epoch follows the clock: a tick that came late is made up at the next
    one, so a deadline doesn't drift with the host's load.
    """

    def __init__(self, engine: wasmtime.Engine):
        self._engine = engine
        self._lock = threading.Lock()
        self._runs = 0
        self._thread: threading.Thread | None = None

    def __enter__(self) -> None:
        with self._lock:
            self._runs += 1
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._tick, daemon=True, name="agentruntime-code"
                )
                self._thread.start()

    def __exit__(self, *exc) -> None:
        with self._lock:
            self._runs -= 1

    def _tick(self) -> None:
        started = time.monotonic()
        ticked = 0
        while True:
            time.sleep(TICK_SECONDS)
            with self._lock:
                if self._runs == 0:
                    self._thread = None
                    return
            due = int((time.monotonic() - started) / TICK_SECONDS)
            while ticked < due:
                self._engine.increment_epoch()
                ticked += 1


_spawning = threading.Lock()


def _spawn(target) -> threading.Thread:
    with _spawning:
        previous = threading.stack_size(THREAD_STACK_BYTES)
        try:
            thread = threading.Thread(target=target, daemon=True, name="agentruntime-code")
            thread.start()
            return thread
        finally:
            threading.stack_size(previous)


def _grant(waiter: asyncio.Future) -> None:
    if not waiter.done():
        waiter.set_result(None)


class WasmSandbox:
    """Runs programs in the pinned interpreters under ``directory``, ``parallel`` at a time."""

    def __init__(self, directory: Path | str | None = None, *, parallel: int = 2):
        self.directory = Path(directory) if directory else default_dir()
        config = wasmtime.Config()
        config.epoch_interruption = True
        config.max_wasm_stack = WASM_STACK_BYTES
        self._engine = wasmtime.Engine(config)
        self._ticker = _Ticker(self._engine)
        # Per interpreter: its compiled module, and the tree of files it reads.
        self._modules: dict[str, tuple[wasmtime.Module, dict]] = {}
        self._lock = threading.Lock()
        self._parallel = parallel
        self._running = 0
        self._waiting: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = deque()
        self._slots = threading.Lock()

    def available(self) -> bool:
        return all((self.directory / artifact.file).is_file() for artifact in (PYTHON, QUICKJS))

    async def prepare(self) -> None:
        """Checks and compiles both interpreters ahead of the first run."""
        for artifact in (PYTHON, QUICKJS):
            await self._in_thread(lambda artifact=artifact: self._module(artifact))

    async def run(
        self,
        language: str,
        code: str,
        limits: CodeLimits,
        files: Mapping[str, bytes] | None = None,
    ) -> CodeResult:
        """One program, in a thread of its own once a slot is free.

        ``files`` are what it may read under ``/input``, by name.

        A caller cancelled while it waits for a slot never runs. Cancelling it
        once its program has started doesn't stop the program: it ends by its
        time limit, its result is dropped and its slot is free again then.
        """
        await self._acquire()

        def work() -> CodeResult:
            try:
                return self._run(language, code, limits, files)
            finally:
                self._release()

        return await self._in_thread(work)

    def run_sync(
        self,
        language: str,
        code: str,
        limits: CodeLimits,
        files: Mapping[str, bytes] | None = None,
    ) -> CodeResult:
        """``run`` for a caller without an event loop; it doesn't take a slot."""
        outcome: list = []

        def target() -> None:
            try:
                outcome.append((self._run(language, code, limits, files), None))
            except BaseException as error:
                outcome.append((None, error))

        _spawn(target).join()
        result, error = outcome[0]
        if error is not None:
            raise error
        return result

    async def _acquire(self) -> None:
        with self._slots:
            if self._running < self._parallel:
                self._running += 1
                return
            entry = (asyncio.get_running_loop(), asyncio.get_running_loop().create_future())
            self._waiting.append(entry)
        try:
            await entry[1]
        except asyncio.CancelledError:
            with self._slots:
                waiting = entry in self._waiting
                if waiting:
                    self._waiting.remove(entry)
            if not waiting:
                # The slot was already handed over: pass it on.
                self._release()
            raise

    def _release(self) -> None:
        with self._slots:
            while self._waiting:
                loop, waiter = self._waiting.popleft()
                try:
                    loop.call_soon_threadsafe(_grant, waiter)
                    return
                except RuntimeError:
                    continue
            self._running -= 1

    async def _in_thread(self, work):
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def settle(result, error) -> None:
            if future.done():
                return
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

        def target() -> None:
            try:
                outcome = (work(), None)
            except BaseException as error:
                outcome = (None, error)
            try:
                loop.call_soon_threadsafe(settle, *outcome)
            except RuntimeError:
                pass

        _spawn(target)
        return await future

    def _module(self, artifact: Artifact) -> tuple[wasmtime.Module, dict]:
        with self._lock:
            loaded = self._modules.get(artifact.name)
            if loaded is None:
                wasm, library = unpacked(artifact, load(artifact, self.directory))
                module = wasmtime.Module(self._engine, wasm)
                check_module(module, artifact)
                loaded = self._modules[artifact.name] = (module, tree(library))
            return loaded

    def _run(
        self,
        language: str,
        code: str,
        limits: CodeLimits,
        files: Mapping[str, bytes] | None = None,
    ) -> CodeResult:
        artifact, args, environment, stdin = guest(language, code)
        module, library = self._module(artifact)
        # The interpreter's own files are shared between runs and never change;
        # the run's input files are its own.
        root = tree({f"{INPUT_DIR}/{name}": data for name, data in (files or {}).items()})
        root.setdefault(INPUT_DIR.encode(), {})
        root = dict(sorted({**library, **root}.items()))
        store = wasmtime.Store(self._engine)
        store.set_limits(
            memory_size=limits.memory_mb << 20,
            table_elements=MAX_TABLE_ELEMENTS,
            memories=1,
            tables=4,
            instances=1,
        )
        store.set_epoch_deadline(math.ceil(limits.seconds / TICK_SECONDS) + 2)
        deadline = time.monotonic() + limits.seconds
        wasi = Wasi(args, stdin, limits.output_bytes, deadline, root=root, environment=environment)
        linker = wasmtime.Linker(self._engine)
        for item in module.imports:
            linker.define(
                store,
                item.module,
                item.name,
                wasmtime.Func(store, item.type, _host(wasi, item.name), access_caller=True),
            )
        ended = (EXITED, 0)
        with self._ticker:
            try:
                instance = linker.instantiate(store, module)
                instance.exports(store)["_start"](store)
            except BaseException as error:
                # How the run ended is what its own calls recorded, never the
                # exception's type: wasmtime keeps a host call's exception in one
                # place for the whole process, so a run ending beside this one
                # can be handed this one's, and this one the other's.
                interrupted = (
                    isinstance(error, wasmtime.Trap)
                    and error.trap_code == wasmtime.TrapCode.INTERRUPT
                )
                if wasi.ended is not None:
                    ended = wasi.ended
                elif interrupted or time.monotonic() >= deadline:
                    ended = (TIMEOUT, None)
                else:
                    ended = (CRASHED, None)
        return CodeResult(
            status=ended[0],
            exit_code=ended[1],
            stdout=wasi.stdout.decode("utf-8", "replace"),
            stderr=wasi.stderr.decode("utf-8", "replace"),
            truncated=wasi.truncated,
        )


def _host(wasi: Wasi, name: str):
    def call(caller: wasmtime.Caller, *args):
        try:
            return wasi.call(name, _Memory(caller), args)
        except ProcExit as exit:
            wasi.ended = (EXITED, exit.code)
            raise
        except DeadlinePassed:
            wasi.ended = (TIMEOUT, None)
            raise
        except BaseException as error:
            if not isinstance(error, IndexError):
                log.warning("code sandbox: a host call failed with %r", error)
            wasi.ended = (CRASHED, None)
            raise

    return call
