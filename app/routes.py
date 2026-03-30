from flask import Blueprint, jsonify, request
from app import services

bp = Blueprint('main', __name__)


@bp.route('/health', methods=['GET'])
def health():
    return jsonify(services.get_health_status())

@bp.route('/documents', methods=['POST'])
def post_documents():
    # Expect a file upload under 'file'
    f = request.files.get('file')
    if not f:
        return jsonify({'error': 'No file uploaded'}), 400

    pdf_bytes = f.read()
    if not pdf_bytes:
        return jsonify({'error': 'Empty file'}), 400

    # Delegate parsing, splitting and storing to services.process_pdf_bytes
    stored = services.process_pdf_bytes(pdf_bytes, filename=f.filename)
    return jsonify({'documents': stored})

@bp.route('/query-documents', methods=['POST'])
def query_documents_route():
    # Accept form data or JSON body with a 'query' field
    query = None
    if request.form:
        query = request.form.get('query')
    if not query:
        # request.get_json(silent=True) may return None
        json_body = request.get_json(silent=True) or {}
        query = query or json_body.get('query')

    if not query:
        return jsonify({'error': 'Missing query parameter'}), 400

    try:
        result = services.query_documents(query)
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500

    return jsonify(result)
