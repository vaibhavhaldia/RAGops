import json

from app.generation.chains import ask


def main():

    print("RAGOps Local Playground")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("Question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            response = ask(question)

            print("\nAnswer:", response["answer"])

            for source in response["sources"]:

                print(
                    f"[{source['id']}]",
                    source["metadata"]["source"]
                )

            print(
                "\nMetrics:",
                json.dumps(
                    response.get("metrics", {})
                )
            )

        except Exception as error:

            print("Request failed:", error)

        print()


if __name__ == "__main__":
    main()