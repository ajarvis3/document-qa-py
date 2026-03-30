from flask import Flask


def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__)
    # Load configuration from config.py (and environment via python-dotenv)
    app.config.from_object('config.Config')

    # Register blueprints / routes
    from app.routes import bp as main_bp
    app.register_blueprint(main_bp)

    return app

