"""Drop and recreate the configured database (DATABASE_URL), then apply every migration.

    python -m scripts.fresh_db

baseline.yml runs this before its second and third index builds, so each paid baseline run sees its own HNSW
graph, as every ci.yml run does. Cluster-wide roles survive; `biz.seed` reconciles them.
"""

from __future__ import annotations

import sys
from urllib.parse import urlsplit

from app import config, db


def main(argv: list[str] | None = None) -> int:
    url = config.database_url()
    name = urlsplit(url).path.lstrip("/")
    if not name or name == "postgres":
        print(f"refusing to recreate database {name or '?'!r}", file=sys.stderr)
        return 2
    db.create_database(name, drop=True, url=url)
    applied = db.migrate(url)
    print(f"recreated {name}; applied {len(applied)} migration(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
