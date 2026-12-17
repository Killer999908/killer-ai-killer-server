"""Data source connectors for Deep Research."""

from killer.connectors._stubs import (
    Attachment,
    BaseConnector,
    Document,
    SyncStatus,
)
from killer.connectors.store import KnowledgeStore

__all__ = ["Attachment", "BaseConnector", "Document", "KnowledgeStore", "SyncStatus"]

# Auto-register built-in connectors
import killer.connectors.obsidian  # noqa: F401

try:
    import killer.connectors.gmail  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.gmail_imap  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.gdrive  # noqa: F401
except ImportError:
    pass  # httpx may not be installed

try:
    import killer.connectors.notion  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.granola  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.gcontacts  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.imessage  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.apple_notes  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.apple_music  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.apple_contacts  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.apple_calendar  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.slack_connector  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.outlook  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.imap  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.gcalendar  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.dropbox  # noqa: F401
except ImportError:
    pass  # httpx may not be installed

try:
    import killer.connectors.whatsapp  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.oura  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.apple_health  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.strava  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.spotify  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.google_tasks  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.weather  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.github_notifications  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.hackernews  # noqa: F401
except ImportError:
    pass

try:
    import killer.connectors.news_rss  # noqa: F401
except ImportError:
    pass
