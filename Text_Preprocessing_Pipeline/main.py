import pandas as pd
from preprocessing import TextPreprocessor


def process_single_text(preprocessor):
    text = input("\nEnter text to preprocess:\n> ")

    processed = preprocessor.preprocess(text)

    print("\nProcessed Output:")
    print(processed)

    stems = preprocessor.stem_tokens(processed)

    print("\nStemmed Version:")
    print(stems)


def process_dataset(preprocessor):
    path = input("\nEnter CSV file path:\n> ")

    try:
        df = pd.read_csv(path)

        if 'text' not in df.columns:
            print("CSV must contain a 'text' column.")
            return

        df['processed'] = df['text'].apply(preprocessor.preprocess)

        df.to_csv("processed_output.csv", index=False)

        print("\nProcessed dataset saved as processed_output.csv")

    except Exception as e:
        print(f"Error: {e}")


def main():
    preprocessor = TextPreprocessor()

    while True:
        print("\n=== TEXT PREPROCESSING PIPELINE ===")
        print("1. Process Single Text")
        print("2. Process Dataset CSV")
        print("3. Exit")

        choice = input("Choose option: ")

        if choice == '1':
            process_single_text(preprocessor)

        elif choice == '2':
            process_dataset(preprocessor)

        elif choice == '3':
            print("Exiting...")
            break

        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()