from flask import Flask
import logging
import sys


def create_app():
    """Create and configure the Flask application."""
    # Configure logging to write to stdout (works well with containers and services)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)

    # Make werkzeug (Flask request logs) visible at INFO level
    logging.getLogger('werkzeug').setLevel(logging.INFO)

    app = Flask(__name__)
    # Load configuration from config.py (and environment via python-dotenv)
    app.config.from_object('config.Config')

    # Register blueprints / routes
    from app.routes import bp as main_bp
    app.register_blueprint(main_bp)

    return app

