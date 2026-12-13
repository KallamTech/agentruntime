import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { EngineTool } from "../host.js";
import { currentJobs } from "../jobs.js";
import { stepProgress } from "../runtime.js";

/** `stop_job`: stop a background job the agent no longer needs; its result never arrives. */
export function createStopJobTool(): EngineTool {
  return tool(
    ({ job }: { job: string }) => {
      const jobs = currentJobs();
      if (jobs === null || !jobs.drop(job)) return `No background job ${job} is open.`;
      const progress = stepProgress();
      ((progress.stopped_jobs ??= []) as string[]).push(job);
      return `Stopped background job ${job}.`;
    },
    {
      name: "stop_job",
      description:
        "Stop a background job that is no longer needed, e.g. when the user says they don't need it any more. " +
        "`job` is the id it started with. Its result will not arrive.",
      schema: z.object({ job: z.string() }),
    },
  ) as unknown as EngineTool;
}
