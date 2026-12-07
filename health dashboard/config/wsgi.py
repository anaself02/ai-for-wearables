"""
WSGI config for config project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/6.1/howto/deployment/wsgi/
"""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')

application = get_wsgi_application()


def _warm_models():
    """Verify and unpickle the frozen models once, in the background, when the
    server starts, so the first Days or Sessions visit does not pay for importing
    scikit-learn. Any problem is left for the page to report."""
    from health import final_models

    try:
        final_models.load()
    except Exception:
        pass


import threading  # noqa: E402

threading.Thread(target=_warm_models, name="warm-models", daemon=True).start()
