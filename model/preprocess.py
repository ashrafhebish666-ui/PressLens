import html
import re

TOPICS = ['World', 'Sports', 'Business', 'Sci/Tech']

def clean(text):
    """Normalize escapes, markup and common wire-service tags."""
    text = html.unescape(str(text).replace('\\', ' ')).lower()
    text = re.sub(r'https?://\S+|<[^>]*>|#\d+;|\b(?:reuters|ap|afp|quot)\b', ' ', text)
    return ' '.join(re.findall(r"[a-z]+(?:'[a-z]+)?", text))
