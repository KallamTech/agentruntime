// The current assistant message id of a run: a mid-turn message moves it, so it travels as a
// mutable `{id}` the stream owner updates in place.

export const REF_KEY = "assistant_message_ref";

export function initAssistantMessageRef(
  configurable: Record<string, unknown>,
  messageId: string | null | undefined,
): { id: string | null } {
  const ref = { id: messageId ? String(messageId) : null };
  configurable[REF_KEY] = ref;
  return ref;
}

export function currentAssistantMessageId(configurable: unknown): string | null {
  if (!configurable || typeof configurable !== "object") return null;
  const c = configurable as Record<string, unknown>;
  const ref = c[REF_KEY];
  if (ref && typeof ref === "object" && (ref as { id?: unknown }).id) return String((ref as { id: unknown }).id);
  const id = c.assistant_message_id;
  return id ? String(id) : null;
}
