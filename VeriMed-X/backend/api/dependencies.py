"""
VeriMed-X — Shared Dependencies
=================================
backend/api/dependencies.py

Module-level singletons imported by both main.py and routes.py.
Lives here (not in main.py) to break the circular import:

    main.py   → imports router from routes.py
    routes.py → needs ledger
    ∴ ledger cannot live in main.py

Solution: both files import ledger from this neutral module.
"""

from backend.db.claim_ledger import ClaimLedger

# Instantiated once at module import time.
# Connected (pool created) during the FastAPI lifespan startup in main.py.
ledger: ClaimLedger = ClaimLedger()
