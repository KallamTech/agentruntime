/** Statuses that say the service didn't do the work: timed out, busy, failing or overloaded. */
export const RETRY_STATUSES: ReadonlySet<number> = new Set([408, 429, 500, 502, 503, 504, 529]);

/** Error codes a service sends with a 429 when the account is out of credit, not busy. */
export const OUT_OF_CREDIT: ReadonlySet<string> = new Set([
  "insufficient_quota",
  "billing_hard_limit_reached",
  "billing_not_active",
]);

/** Whether a call the service answered with `status` (and its error's code and type) is worth trying again. */
export function retriedStatus(status: number, ...named: unknown[]): boolean {
  return RETRY_STATUSES.has(status) && !named.some((n) => typeof n === "string" && OUT_OF_CREDIT.has(n));
}

/**
 * An OpenAI-client error raised in transit, not on the request's merits: a connection error, or
 * an `APIError` without an HTTP status (a proxy reporting a failure inside an open stream).
 * Duck-typed on the `openai` package's error classes, which this package does not depend on.
 */
export function isOpenAITransportError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const names: string[] = [];
  for (let proto: object | null = Object.getPrototypeOf(error); proto; proto = Object.getPrototypeOf(proto)) {
    names.push((proto as { constructor: { name: string } }).constructor.name);
  }
  if (names.includes("APIConnectionError")) return true;
  const { status, code, type } = error as { status?: unknown; code?: unknown; type?: unknown };
  if (!names.includes("APIError")) return false;
  return status === undefined || status === null || retriedStatus(Number(status), code, type);
}
