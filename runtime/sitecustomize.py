"""Apply the declared model runtime in fresh native worker processes."""
import json
import os
import traceback

config=os.environ.get('FEDGFM_MODEL_CONFIG')
if config:
    try:
        from fedgfm_privacy.public.runtime import install
        with open(config) as stream:
            install(json.load(stream))
    except Exception:
        traceback.print_exc()
        os._exit(2)
