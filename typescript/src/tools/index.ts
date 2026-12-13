// The engine's own tools, as modules a host may include or leave out.

import { EngineLimits, ToolPolicy } from "../host.js";
import { ToolModule } from "../modules.js";
export { PLAN } from "../plan.js";
import { createNoteTool, NOTE_TOOL, SCRATCHPAD_MODULE } from "../scratchpad.js";
import { createAskUserTool } from "./ask-user.js";
import { createCalcTool } from "./calc.js";
import { createSourcesTool } from "./cite-sources.js";
import { createStopJobTool } from "./stop-job.js";

export const ASK_USER = new ToolModule({
  name: "ask_user",
  build: () => [createAskUserTool()],
  policy: new ToolPolicy({ pausing: ["ask_user"], untracked: ["ask_user"] }),
});

export const CALC = new ToolModule({
  name: "calc",
  build: () => [createCalcTool()],
  policy: new ToolPolicy({ untracked: ["calc"], repeatFree: ["calc"] }),
});

export const CITATIONS = new ToolModule({
  name: "citations",
  build: (request) => [createSourcesTool(request.sources)],
  policy: new ToolPolicy({ untracked: ["cite_sources"], repeatFree: ["cite_sources"] }),
});

export const JOBS = new ToolModule({
  name: "jobs",
  build: () => [createStopJobTool()],
  policy: new ToolPolicy({ untracked: ["stop_job"] }),
});

export const SCRATCHPAD = new ToolModule({
  name: SCRATCHPAD_MODULE,
  build: (request) => [
    createNoteTool(request.scratchpad ?? [], (request.host?.limits ?? new EngineLimits()).scratchpadChars),
  ],
  policy: new ToolPolicy({ untracked: [NOTE_TOOL] }),
});

export const BUILTIN_MODULES: readonly ToolModule[] = [ASK_USER, CALC, CITATIONS];

export { calc, CalcError, createCalcTool, evaluateExpression } from "./calc.js";
export { createAskUserTool } from "./ask-user.js";
export { createSourcesTool } from "./cite-sources.js";
export { createStopJobTool } from "./stop-job.js";
