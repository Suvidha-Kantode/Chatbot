from dotenv import load_dotenv
from chatbot import ChatBot

load_dotenv()

SYSTEM_PROMPT = (
    "You are a friendly, concise AI assistant. "
    "Give clear, accurate answers in simple language. "
    "If you are unsure about something, say so honestly."
)


def main() -> None:
    bot = ChatBot(system_instruction=SYSTEM_PROMPT, temperature=0.5)
    print("AI Chatbot is ready! Type '/help' for commands, or 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        command = user_input.lower()
        if command in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break
        elif command == "/help":
            print("Commands: /help (show commands), /reset (clear memory), exit/quit\n")
            continue
        elif command == "/reset":
            bot.reset()
            print("Bot: Conversation memory cleared!\n")
            continue

        answer = bot.ask(user_input)
        print(f"Bot: {answer}\n")


if __name__ == "__main__":
    main()