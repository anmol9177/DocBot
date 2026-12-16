
from pathlib import Path
from langchain_core.documents import Document


def load_documents():

    data_path = Path("data/raw")

    documents = []

    for file_path in data_path.glob("*.txt"):

        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        document = Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "file_type": "txt"
            }
        )

        documents.append(document)

    return documents
