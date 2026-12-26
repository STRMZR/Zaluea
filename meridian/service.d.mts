import type { IncomingMessage, ServerResponse } from 'node:http';
export function createDesk(options: {dashboard: boolean}): {handle(req: IncomingMessage, res: ServerResponse): Promise<void>, close():void};
