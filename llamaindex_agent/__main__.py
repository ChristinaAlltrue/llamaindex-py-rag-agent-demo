"""Selector menu for the LlamaIndex agent examples."""
import asyncio

from .gemini_agent import main as gemini_main
from .openai_agent import main as openai_main


def main() -> None:
    while True:
        print("\n" + "=" * 36)
        print("  LlamaIndex Agent Console")
        print("=" * 36)
        print("1. OpenAI agent (gpt-4.1-mini)")
        print("2. Gemini agent (gemini-2.5-flash)")
        print("3. Exit")
        print("=" * 36)

        choice = input("\nSelect an agent to run (1-3): ").strip()

        if choice == "1":
            asyncio.run(openai_main())
        elif choice == "2":
            asyncio.run(gemini_main())
        elif choice == "3" or choice.lower() == "exit":
            print("Goodbye!")
            break
        else:
            print("Invalid selection. Please try again.")


if __name__ == "__main__":
    main()
