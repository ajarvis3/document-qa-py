from app import create_app

app = create_app()


if __name__ == '__main__':
    # Disable the reloader so we only run a single process and logs go to the
    # same stdout stream. The app's DEBUG setting still controls debug mode.
    app.run(host='127.0.0.1', port=5000, debug=app.config.get('DEBUG', True), use_reloader=False)

