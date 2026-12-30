import unittest

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from database import crud
from database.connection import Base


class DatabaseCRUDTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:", future=True)

        @event.listens_for(self.engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, future=True)
        self.db = self.SessionLocal()

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def test_conversation_lifecycle(self) -> None:
        conv = crud.create_conversation(self.db, "CAO Study Session")
        self.assertIsNotNone(conv.id)
        self.assertEqual(conv.title, "CAO Study Session")

        fetched = crud.get_conversation(self.db, conv.id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.title, "CAO Study Session")

        all_convs = crud.list_conversations(self.db)
        self.assertEqual(len(all_convs), 1)

        renamed = crud.rename_conversation(self.db, conv.id, "Updated Title")
        self.assertIsNotNone(renamed)
        self.assertEqual(renamed.title, "Updated Title")

        self.assertTrue(crud.delete_conversation(self.db, conv.id))
        self.assertIsNone(crud.get_conversation(self.db, conv.id))
        self.assertFalse(crud.delete_conversation(self.db, conv.id))

    def test_messages_order_and_limit(self) -> None:
        conv = crud.create_conversation(self.db, "History Test")
        crud.add_message(self.db, conv.id, "user", "What is RAM?")
        crud.add_message(self.db, conv.id, "assistant", "RAM is volatile memory.")
        crud.add_message(self.db, conv.id, "user", "What about ROM?")
        crud.add_message(self.db, conv.id, "assistant", "ROM is non-volatile memory.")

        all_msgs = crud.get_messages(self.db, conv.id)
        self.assertEqual(len(all_msgs), 4)
        self.assertEqual(all_msgs[0].content, "What is RAM?")
        self.assertEqual(all_msgs[-1].content, "ROM is non-volatile memory.")

        latest_two = crud.get_messages(self.db, conv.id, limit=2)
        self.assertEqual([m.content for m in latest_two], [
            "What about ROM?",
            "ROM is non-volatile memory.",
        ])

    def test_delete_conversation_cascades_messages(self) -> None:
        conv = crud.create_conversation(self.db, "Cascade Test")
        crud.add_message(self.db, conv.id, "user", "Hello")
        crud.add_message(self.db, conv.id, "assistant", "Hi there!")

        self.assertTrue(crud.delete_conversation(self.db, conv.id))
        self.assertEqual(crud.get_messages(self.db, conv.id), [])

    def test_document_and_chunks_persistence(self) -> None:
        doc = crud.create_document(
            self.db,
            filename="CAO Question Bank.pdf",
            file_type=".pdf",
            file_path=None,
        )
        self.assertEqual(doc.processing_status, "uploaded")

        sample_chunks = [
            {"text": "Question 1: Name two supercomputers.", "embedding": [0.1, 0.2, 0.3]},
            {"text": "Question 2: Function of input unit.", "embedding": [0.4, 0.5, 0.6]},
        ]
        saved = crud.save_document_chunks(self.db, doc.id, sample_chunks)
        self.assertEqual(len(saved), 2)

        refreshed = crud.get_document(self.db, doc.id)
        self.assertEqual(refreshed.processing_status, "processed")

        vector_chunks = crud.get_all_vector_chunks(self.db)
        self.assertEqual(len(vector_chunks), 2)
        self.assertEqual(vector_chunks[0]["source"], "CAO Question Bank.pdf")
        self.assertEqual(vector_chunks[0]["embedding"], [0.1, 0.2, 0.3])

        # Re-processing replaces old chunks cleanly
        crud.save_document_chunks(
            self.db,
            doc.id,
            [{"text": "Updated chunk.", "embedding": [0.9, 0.8, 0.7]}],
        )
        self.assertEqual(len(crud.get_all_vector_chunks(self.db)), 1)

        # Deleting the document cascades and removes chunks
        self.assertTrue(crud.delete_document(self.db, doc.id))
        self.assertEqual(crud.get_all_vector_chunks(self.db), [])

    def test_invalid_inputs_raise_errors(self) -> None:
        conv = crud.create_conversation(self.db, "Validation Test")

        with self.assertRaises(ValueError):
            crud.add_message(self.db, conv.id, "system", "Invalid role")

        with self.assertRaises(ValueError):
            crud.rename_conversation(self.db, conv.id, "   ")

        with self.assertRaises(ValueError):
            crud.add_message(self.db, 9999, "user", "Missing conversation")

        with self.assertRaises(ValueError):
            crud.create_document(self.db, "bad.pdf", ".pdf", processing_status="unknown")


if __name__ == "__main__":
    unittest.main()
