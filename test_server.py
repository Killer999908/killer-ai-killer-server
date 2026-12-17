#!/usr/bin/env python3
"""Test server for debugging."""

from killer.server.app import create_app
from killer.engine import get_engine
from killer.core.config import load_config
from killer.core.events import EventBus

config = load_config()
bus = EventBus(record_history=False)
resolved = get_engine(config, None, model='killer-free')
if resolved:
    engine_name, engine = resolved
    app = create_app(engine, 'killer-free', bus=bus, engine_name=engine_name)
    health_exists = any(hasattr(r, 'path') and r.path == '/health' for r in app.routes)
    print('Health route exists:', health_exists)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8002, log_level='info')