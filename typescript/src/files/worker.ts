// The worker that reads one file for `isolate.run`; built to `dist/files/worker.js`.

import { isMainThread, parentPort, workerData } from "node:worker_threads";

import { answer, type Job } from "./serve.js";

if (!isMainThread && parentPort && (workerData as { agentruntimeFiles?: boolean } | null)?.agentruntimeFiles) {
  const port = parentPort;
  port.once("message", (job: Job) => {
    void answer(job).then(([reply, transfer]) => port.postMessage(reply, transfer));
  });
  port.postMessage({ ready: true });
}
