"""Tests hérités : travailler dans une base temporaire, jamais dans les comptes du projet."""
import os
import tempfile
import unittest
from pathlib import Path
from src.models.database import Database
from src.models.session import Session


class UnitTest(unittest.TestCase):
    def setUp(self):
        self.original_directory = Path.cwd()
        self.temporary = tempfile.TemporaryDirectory()
        os.chdir(self.temporary.name)
        Path('data').mkdir()
        self.db = Database()
        self.db.setup()

    def tearDown(self):
        self.db.close()
        os.chdir(self.original_directory)
        self.temporary.cleanup()

    def test_execute(self):
        self.assertIsNotNone(self.db.execute('SELECT * FROM users'))

    def test_commit(self):
        session = Session('test@example.com', 'test-only')
        self.db.execute(f"INSERT INTO users(email,password) VALUES ('{session.email}', '{session.hash()}')")
        self.db.commit()
        other = Database()
        try:
            row = other.execute("SELECT uid FROM users WHERE email='test@example.com'").fetchone()
            self.assertIsNotNone(row)
        finally:
            other.close()
