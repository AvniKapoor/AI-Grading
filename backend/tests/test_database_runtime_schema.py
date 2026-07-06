from sqlalchemy import create_engine, inspect, text

from app.database import _ensure_runtime_schema


def test_runtime_schema_adds_raw_answer_text_for_existing_answers_table(tmp_path) -> None:
    database_path = tmp_path / "runtime-schema.sqlite3"
    engine = create_engine(f"sqlite:///{database_path}")

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE answers (
                    id INTEGER PRIMARY KEY,
                    submission_id INTEGER NOT NULL,
                    question_id INTEGER NOT NULL,
                    answer_text TEXT NOT NULL DEFAULT '',
                    confidence FLOAT NOT NULL DEFAULT 0,
                    page_numbers TEXT,
                    match_tier VARCHAR(40) NOT NULL DEFAULT 'missing',
                    mapping_reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT
                )
                """
            )
        )
        _ensure_runtime_schema(conn)

    columns = {column["name"] for column in inspect(engine).get_columns("answers")}
    assert "raw_answer_text" in columns
