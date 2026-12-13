import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { SourceCollector } from "../citations.js";
import type { EngineTool } from "../host.js";

const DESCRIPTION = `Record sources for citation in the response.

Call this to explicitly cite document or web sources.

Args:
    sources: List of source objects. Each can have:
        - document_id and page_numbers for document sources
        - url and title for web sources
        If no sources to cite, pass an empty list or omit.

Returns:
    Confirmation message.`;

/** `cite_sources`: record document or web sources the answer cites. */
export function createSourcesTool(collector: SourceCollector): EngineTool {
  const idKey = collector.fmt.idKey;
  return tool(
    ({ sources }: { sources?: unknown[] | Record<string, unknown> | null }) => {
      if (sources === null || sources === undefined) return "No sources to record.";
      let entries: Record<string, unknown>[];
      let ignored = 0;
      if (!Array.isArray(sources) && typeof sources === "object") {
        if (!Object.keys(sources).length) return "No sources to record.";
        entries = [sources];
      } else if (Array.isArray(sources)) {
        if (!sources.length) return "Recorded 0 source citations.";
        entries = sources.filter(
          (item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item),
        );
        ignored = sources.length - entries.length;
      } else {
        return "Invalid sources payload. Expected a list of source objects.";
      }
      if (!entries.length) {
        return ignored
          ? `Recorded 0 source citations. Ignored ${ignored} invalid source entries.`
          : "No sources to record.";
      }
      const before = collector.getAll().length;
      collector.addExplicitSources(entries);
      const recorded = collector.getAll().length - before;
      if (ignored) {
        return `Recorded ${recorded} source citations. Ignored ${ignored} invalid source entr${ignored === 1 ? "y" : "ies"}.`;
      }
      return `Recorded ${recorded} source citations.`;
    },
    {
      name: "cite_sources",
      description: idKey !== "document_id" ? DESCRIPTION.replace(/document_id/g, idKey) : DESCRIPTION,
      schema: z.object({
        sources: z
          .union([z.array(z.any()), z.record(z.string(), z.any())])
          .nullable()
          .optional(),
      }),
    },
  ) as unknown as EngineTool;
}
