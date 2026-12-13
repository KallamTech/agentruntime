/** Where the engine reports what it does; silent until a host sets one (`setLogger(console)`). */
export interface Logger {
  debug(message: string, ...args: unknown[]): void;
  info(message: string, ...args: unknown[]): void;
  warn(message: string, ...args: unknown[]): void;
  error(message: string, ...args: unknown[]): void;
}

const silent: Logger = {
  debug: () => undefined,
  info: () => undefined,
  warn: () => undefined,
  error: () => undefined,
};

export const log: Logger = { ...silent };

export function setLogger(logger: Logger | null): void {
  Object.assign(log, logger ?? silent);
}
