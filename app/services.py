from typing import List, Dict, Optional


def get_health_status() -> Dict[str, str]:
    return {'status': 'ok'}


def list_documents(query: Optional[str] = None) -> List[Dict]:
    """Return a placeholder list of documents. In the full port this would
    call a repository or external search. For now return static examples.
    """
    examples = [
        {'id': 1, 'title': 'Sample Document', 'snippet': 'This is a sample.'},
        {'id': 2, 'title': 'Another Doc', 'snippet': 'Another example.'},
    ]
    if query:
        q = query.lower()
        return [d for d in examples if q in d['title'].lower() or q in d['snippet'].lower()]
    return examples

