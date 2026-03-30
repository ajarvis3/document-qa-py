from flask import Blueprint, jsonify, request
from app.services import get_health_status, list_documents

bp = Blueprint('main', __name__)


@bp.route('/health', methods=['GET'])
def health():
    return jsonify(get_health_status())


@bp.route('/documents', methods=['GET'])
def documents():
    # No DB: return empty list or accept a sample query param
    q = request.args.get('q')
    docs = list_documents(q)
    return jsonify({'documents': docs})

