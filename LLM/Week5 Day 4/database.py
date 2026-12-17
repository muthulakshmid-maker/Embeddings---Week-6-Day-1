class DatabaseSession:
    """Simulate a database session."""

    def __init__(self):
        self.connected = True

    def close(self):
        self.connected = False
        print("Database session closed")


def get_db():
    """Provide a database session."""

    db = DatabaseSession()

    try:
        yield db
    finally:
        db.close()
