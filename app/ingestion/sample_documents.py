from langchain_core.documents import Document


def get_sample_documents() -> list[Document]:

    records = [
        (
            "policy-001",
            "leave-policy.txt",
            "Employees receive 24 annual leave "
            "days per calendar year."
        ),
        (
            "policy-002",
            "remote-work.txt",
            "Employees may work remotely for "
            "up to three days per week."
        ),
        (
            "policy-003",
            "security-policy.txt",
            "All employees must enable "
            "multi-factor authentication."
        ),
        (
            "policy-004",
            "expense-policy.txt",
            "Expense reimbursement requests "
            "must be submitted within 30 days."
        ),
        (
            "policy-005",
            "training-policy.txt",
            "Employees receive an annual professional "
            "development allowance of 500 dollars."
        )
    ]

    return [
        Document(
            page_content=text,
            metadata={
                "tenant_id": "demo",
                "document_id": document_id,
                "source": source,
                "page": 1,
                "version": 1,
                "chunk_index": 0
            }
        )
        for document_id, source, text in records
    ]