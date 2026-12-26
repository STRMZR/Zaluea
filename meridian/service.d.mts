import type { IncomingMessage, ServerResponse } from 'node:http';
export function createDesk(options: {dashboard: boolean, phone?: boolean}): {key: string, handle(req: IncomingMessage, res: ServerResponse): Promise<void>, close():void};
