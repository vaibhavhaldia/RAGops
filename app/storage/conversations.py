from uuid import uuid4

from sqlalchemy import JSON, Column, ForeignKey, Integer, String, Table, select

from app.generation.chains import abstain, ask
from app.storage.document_catalog import engine, published_versions, schema

conversations = Table(
    "conversations",
    schema,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", String(128), nullable=False),
)
turns = Table(
    "conversation_turns",
    schema,
    Column("conversation_id", ForeignKey("conversations.id"), primary_key=True),
    Column("number", Integer, primary_key=True),
    Column("question", String(2000), nullable=False),
    Column("response", JSON, nullable=False),
)


class ConversationNotFound(Exception):
    pass


def _conversation(tenant_id: str, conversation_id: str):
    return select(conversations.c.id).where(
        conversations.c.id == conversation_id,
        conversations.c.tenant_id == tenant_id,
    )


def _turns(conversation_id: str):
    return select(turns).where(turns.c.conversation_id == conversation_id)


def query(tenant_id: str, question: str, k: int, conversation_id: str | None):
    with engine().begin() as conn:
        previous = None
        if conversation_id is None:
            conversation_id = str(uuid4())
            conn.execute(
                conversations.insert().values(id=conversation_id, tenant_id=tenant_id)
            )
        else:
            owner = conn.scalar(
                _conversation(tenant_id, conversation_id).with_for_update()
            )
            if owner is None:
                raise ConversationNotFound
            previous = (
                conn.execute(
                    _turns(conversation_id).order_by(turns.c.number.desc()).limit(1)
                )
                .mappings()
                .first()
            )

        # Only previous user text is reused. Evidence is always retrieved for this turn.
        response = ask(
            question,
            tenant_id,
            k,
            previous_question=previous["question"] if previous else None,
        )
        number = previous["number"] + 1 if previous else 1
        conn.execute(
            turns.insert().values(
                conversation_id=conversation_id,
                number=number,
                question=question,
                response=response,
            )
        )
    return {
        "conversation_id": conversation_id,
        "number": number,
        "question": question,
        **response,
    }


def history(tenant_id: str, conversation_id: str, limit: int, before: int | None):
    with engine().connect() as conn:
        if conn.scalar(_conversation(tenant_id, conversation_id)) is None:
            raise ConversationNotFound
        statement = (
            _turns(conversation_id).order_by(turns.c.number.desc()).limit(limit + 1)
        )
        if before is not None:
            statement = statement.where(turns.c.number < before)
        entries = conn.execute(statement).mappings().all()

    def managed_sources(entry):
        return {
            (meta["document_id"], meta["version"], meta.get("publication_id", ""))
            for source in entry["response"]["sources"]
            if (meta := source["metadata"]).get("managed")
        }

    page = entries[:limit]
    active = published_versions(
        tenant_id, set().union(*(managed_sources(entry) for entry in page))
    )
    results = []
    for entry in reversed(page):
        response = entry["response"]
        if not managed_sources(entry).issubset(active):
            response = abstain("A source version is no longer published")
        results.append(
            {"number": entry["number"], "question": entry["question"], **response}
        )
    return {
        "conversation_id": conversation_id,
        "turns": results,
        "next_before": page[-1]["number"] if len(entries) > limit else None,
    }
