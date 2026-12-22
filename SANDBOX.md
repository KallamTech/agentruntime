# The code sandbox

How `run_code` (SPEC §24) runs a program the model wrote without giving it anything of the host, and how it hands that program files to read without giving it a filesystem. This document is the reasoning behind the design: what is defended, how, and what is left.

## The threat

The code comes from the model. The model may have read a document, a web page or a tool result written by someone who wants the code to do harm, so every program is treated as written by an attacker who knows the sandbox. The attacker wants one of:

1. **To read** something: files, environment variables, keys, other users' data, the host's memory.
2. **To send** something out, or fetch something in: any network access, including to the cloud metadata address and to services on localhost.
3. **To stay**: change the interpreter, a file or any state so a later run, or another user's run, is affected.
4. **To break out**: run native code in the host process, or start a process.
5. **To exhaust** the host: CPU, memory, disk, output.

## The design in one paragraph

The program runs inside an interpreter (CPython or QuickJS) that is itself compiled to WebAssembly. A WebAssembly module can do nothing but compute, except through the functions the host hands it at start. AgentRuntime hands it twenty-eight, written by hand: arguments, a fixed environment, stdin, capped stdout and stderr, a clock, random bytes, a sleep, an exit, and reading from a tree of files. That tree is not a filesystem: it is byte strings in the host's memory (the interpreter's own library, and the files the host chose to give this run), looked up by name in a dictionary. No function touches the host's disk or opens a socket, because none exists: "nothing of the host's filesystem, no network" is not a filter that could have a gap, it is the absence of any code that does those things. Every run is a new instance that is thrown away.

## The layers

**1. No capability to misuse.** A filter-based sandbox (seccomp profiles, path allow-lists, Deno or Node permission flags) starts from everything and takes things away; one missed case is an escape. This one starts from nothing. The guest's whole view of the outside is its import table, and the sandbox refuses to load a module that imports anything other than `wasi_snapshot_preview1` functions. Those are implemented in `wasi.py` and `wasi.ts`, a few hundred lines each, in memory-safe languages:
   - Descriptors 0, 1 and 2 are stdin, stdout and stderr. Descriptor 3 is the root of the in-memory tree. Every socket call answers "bad descriptor".
   - A path is resolved by walking that tree, name by name, in the sandbox's own code. There is no host path behind any name, so there is nothing for `..`, a symlink or an odd encoding to escape to: `..` at the root is refused, absolute paths are refused, and nothing in the tree is a link. A traversal bug here could at worst reach another part of the same tree, all of which the program may read anyway.
   - The tree is read-only by construction. No call writes to it: opening for writing, creating, truncating, appending, renaming, removing and linking all answer "read-only file system". The interpreter's library is shared by every run because nothing can change it.
   - The environment and the arguments are fixed by the sandbox.
   - The host's WASI implementations (wasmtime's, Node's `node:wasi`) are not used at all. They are built to give guests the host's files; here there is nothing to configure wrongly.

**2. Two walls, not one.** To run native code in the host, an attacker needs a memory-safety bug in the interpreter *and then* an escape from the WebAssembly engine. The first alone gains nothing: the interpreter's memory is the guest's linear memory, with no host pointer in it, and WebAssembly keeps code and data apart (no new code can be written, indirect calls are type-checked against a fixed table). The second is much harder than usual, because the WebAssembly being run is never the attacker's: it is a pinned, known build. An attacker controls the data that build processes, not the instructions the engine compiles. This is the main reason for running an interpreter inside WebAssembly rather than running the program in a JavaScript isolate or a permission-flagged runtime, where the attacker's code goes straight to the JIT.

**3. Pinned interpreters.** The two builds are named by SHA-256 and size in the source (`ARTIFACTS`). A file that doesn't match is refused every time it is loaded, the bytes checked are the bytes compiled, and a download that doesn't match is never written to disk. Downloads stay on https through every redirect. The scripts that run inside QuickJS (the prelude and the TypeScript stripper) are pinned the same way, and are built reproducibly by `sandbox/build.mjs`. TypeScript's types are stripped *inside* the sandbox, so a bug in the stripper is a bug in the guest.

**4. Nothing kept.** One instance per run. Its memory is the only thing a program can change, and it is thrown away. The files it sees can't be changed at all. Tests plant state in the interpreter and in global objects, try every way of writing to the library and to the input files, and check the next run sees none of it.

**5. Limits enforced from outside.**
   - *Time.* Python: wasmtime's epoch interruption, which stops a loop that never calls the host. TypeScript: the run's worker thread is ended. A sleep is cut at the limit.
   - *Memory.* The instance's memory cannot grow past the limit; the interpreter sees an allocation failure and raises its own out-of-memory error. Python uses wasmtime's store limits. V8 has no per-instance limit, so the TypeScript side writes the limit into the module's memory declaration before compiling it.
   - *Output.* Each stream is kept up to a fixed number of bytes in memory; nothing is written to disk.
   - *Stack.* Runaway recursion ends inside the guest. QuickJS is given a stack limit of its own that is reached before any host's, so it raises its usual `RangeError`; CPython has its recursion limit. Past those (pathological nesting in a parser, say) the WebAssembly engine's stack limit ends the run as a crash: wasmtime's, on a thread whose stack is sized to hold it, or V8's.
   - *Concurrency.* At most `parallel` runs at once, so the worst case is `parallel × memory_mb` of guest memory, plus in TypeScript each worker's own heap (capped at 80 MB) and the output buffers.

**6. Small host surface.** A guest can pass any numbers to the twenty-eight calls. All pointers are read as unsigned and checked against the guest's memory; one out of range ends the run. Vector counts, subscription counts, random-byte requests, path lengths and open descriptors are capped. `conformance/code/guests.json` holds hand-written modules that do exactly these things.

**7. The clock moves in milliseconds and starts at the run.** Timing attacks on the host need a fine clock. An interpreted program inside WebAssembly is already a poor place to mount one; the coarse clock makes it poorer, though a program can still count loop iterations between ticks. The monotonic clock counts from the run's start, so it doesn't give away how long the host has been up.

**8. Outcomes are kept per run.** How a run ended is recorded on the run's own state by the call that ended it. The Python side must not read it off the exception that comes out of the engine: wasmtime's Python binding keeps a host call's exception in one place for the whole process, so two runs ending together can be handed each other's. A test runs time-aligned programs with different exit codes side by side.

## What it does not do

- **No files out, no packages, no network.** By design. Data goes in as part of the code or as read-only input files the host chooses, and comes out as printed text: a program can't produce a file. Python has its standard library only (no numpy or pandas); JavaScript has the language's built-ins only.
- **Input files make the output outside content.** A program can print what its input files hold, so with input files the guard must treat `run_code`'s result as outside content: wrapped, and marking the turn. The module enforces this rather than trusting configuration: built with `files`, it refuses to build its tool while the guard lists `run_code` as content-free (SPEC §24.1). The guard also adds no `Sources:` line to a program's output, so a file can't have its text attributed to a document by printing that document's marker. The sandbox still gives the program nowhere to send anything.
- **A content-free `run_code` can re-encode text.** Without input files a host may list `run_code` as content-free. In a turn that has read outside content, a program can then turn a passage into a form the guard's copied-passage check no longer matches. A model could do the same by rewording; the option is there for hosts that would rather not have calculations mark the turn, and SPEC §24.1 states the cost.
- **Which files a run gets is the host's decision.** The sandbox gives a program exactly the files it is handed. Handing one user's files to another user's run would be the host's bug, not something the sandbox can catch.
- **It is not a second user-data boundary.** Whatever the model puts in the code, the program can print. That is the same text the model already had.
- **The interpreter's own library is still importable.** In QuickJS `import("qjs:std")` works even though the globals are removed. It has nothing to reach (see the `javascript_interpreter_library` vector), so removing the globals is tidiness, not the boundary.
- **A cancelled run in Python runs to its time limit, once it has started.** wasmtime's Python API can't interrupt one store from another thread. The result is dropped and the slot is freed when it ends. A run cancelled while it still waits for a slot never starts. TypeScript ends the worker at once.
- **The result text is not tamper-proof against what the program prints.** A program can print a line that looks like `[exit code 1]`, `[stderr]` or `[crashed: …]`, and so can an input file it echoes. The real status line is always the last one, and a clean exit has none, so printed text can make a run look failed but cannot hide a real failure. The model should read the output as the program's, not as the engine's.
- **CPU is bounded per run, not shared fairly.** A host that worries about many users running code at once sets `parallel` and `seconds` to what it can afford.

## What is left

- **A bug in the WebAssembly engine** (wasmtime, V8) reachable from a fixed, trusted module through its data alone. Keep wasmtime and Node patched. The pin on wasmtime is one major version, so an upgrade is a reviewed change with the vectors run against it.
- **A bug in the twenty-eight calls.** They are small, covered line by line in both languages, and can't corrupt host memory, so a bug is a logic error: at worst wrong data in the guest's own memory, or a file of the run's own tree where another was meant.
- **The archive reader.** CPython comes as a zip archive, unpacked in the host's memory: Python's `zipfile`, and in TypeScript a small reader of our own over Node's `zlib`. It only ever sees bytes whose SHA-256 has just been checked against the pin, it is bounded by the sizes the archive declares, and both readers refuse anything unusual (encryption, other compression, a size or CRC that doesn't match, a file and a folder of one name) rather than guess.
- **Host memory for files.** The library (about 12 MB) is held once per sandbox. A run's input files (16 MiB at most by default) are copied once when the call is made and held for the run, on top of the guest's own memory limit. The copy is the files' own bytes only: a small view of a large buffer brings nothing else along. In TypeScript a compiled interpreter is also kept per distinct memory limit a host uses; hosts use one.
- **The Python host slows down with many runs at once.** Every call a guest makes is answered by Python code under the interpreter lock, and CPython makes a few hundred at start. Two runs at once (the default) don't notice; beyond about eight, start-up takes a good part of a second, which counts against the time limit. The Node host runs each guest in its own thread and doesn't have this.
- **Interpreter bugs stay in the guest.** CPython 3.15 and QuickJS are current builds, pinned; a bug in either is a bug inside the WebAssembly instance (layer 2). Moving to a newer build is a change to one entry in `ARTIFACTS`.
- **Denial of service within the limits.** A program may use all of its time and memory. That is what the limits are for.
- **A starved host stops runs late.** The time limit is driven by the host's clock from a host thread (Python) or the event loop (Node). If the host process itself is blocked, a loop that makes no host call runs on until the host gets to run again. Keep the event loop free; the engine's own formatting of results is linear in their size.
- **Hand-made modules are less uniform than the pinned ones.** For a module that isn't one of the pinned builds (which the sandbox never loads) the two hosts differ in corners: import signatures aren't checked beyond their module and kind, and a guest using WebAssembly exception handling could catch the host's exit on Node and run on until the time limit. None of it reaches the host.

## Bringing your own sandbox

`Sandbox` is one method. A host with stronger isolation available (a microVM per run, a remote execution service) can use it instead, as long as it holds to SPEC §24.2. Run `conformance/code/sandbox.json` against it: the vectors try the filesystem, the network, processes, the environment and each limit.

## Operating it

```
python -m agentruntime.code fetch      # npm: npx agentruntime-code fetch
python -m agentruntime.code check      # npm: npx agentruntime-code check
```

`fetch` downloads the two interpreters (about 17 MB) into `AGENTRUNTIME_CODE_DIR`, or `~/.cache/agentruntime/code`. Do it when building an image or an app bundle, not at run time: the sandbox never downloads anything itself, so an offline host works once the files are there. `check` runs one program per language.

To change an interpreter, change its entry in `ARTIFACTS` in both languages (a test compares them), fetch it, and run the vectors. A changed expectation in `conformance/code/` is a change to the contract and should be read as one.
