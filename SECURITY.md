# Security policy

Please report vulnerabilities privately, not in public issues.

- Preferred: GitHub's **Report a vulnerability** button under this repository's **Security** tab.
- Or email **info@kallam.ai** with "security" in the subject.

Include the affected package (Python or TypeScript) and version or commit, steps to reproduce and
the impact you see. We'll acknowledge reports within 3 business days and keep you updated until a
fix ships. Fixes are released on the latest version only.

## Scope

The engine runs tools and model output on behalf of an application. Reports that matter most:

- a way for model output or tool output to bypass the host's guard (`ToolGuard`) or tool policy;
- one thread's run, inbox or stored results reaching another thread;
- SQL injection or privilege problems in the Postgres stores;
- denial of service through the thread document, inbox or result store.

The engine's own prompts and the application's tools are the host's responsibility.
