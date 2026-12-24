from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from chatbot import ChatBot

load_dotenv()

app = FastAPI(title="LLM Doc Assistant")
bot = ChatBot(
    system_instruction=(
        "You are a friendly, concise AI assistant. "
        "Give clear, accurate answers in simple language."
    ),
    temperature=0.5,
)


class ChatRequest(BaseModel):
    message: str


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AI Chatbot</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 700px; margin: 40px auto; padding: 0 16px; background: #f5f7fb; }
    h2 { color: #222; }
    #chat { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 16px; height: 400px; overflow-y: auto; margin-bottom: 12px; }
    .msg { margin: 8px 0; padding: 8px 12px; border-radius: 6px; white-space: pre-wrap; }
    .user { background: #e3f2fd; text-align: right; }
    .bot { background: #f1f3f4; }
    .row { display: flex; gap: 8px; }
    input { flex: 1; padding: 10px; font-size: 15px; border: 1px solid #ccc; border-radius: 6px; }
    button { padding: 10px 16px; font-size: 15px; border: none; border-radius: 6px; cursor: pointer; background: #1a73e8; color: #fff; }
    button.reset { background: #5f6368; }
  </style>
</head>
<body>
  <h2>AI Chatbot</h2>
  <div id="chat"></div>
  <div class="row">
    <input id="input" type="text" placeholder="Type a message..." />
    <button onclick="sendMessage()">Send</button>
    <button class="reset" onclick="resetChat()">Reset</button>
  </div>
  <script>
    const chat = document.getElementById("chat");
    const input = document.getElementById("input");

    function addMsg(text, cls) {
      const div = document.createElement("div");
      div.className = "msg " + cls;
      div.textContent = text;
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    async function sendMessage() {
      const msg = input.value.trim();
      if (!msg) return;
      input.value = "";
      addMsg("You: " + msg, "user");
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg })
      });
      const data = await res.json();
      addMsg("Bot: " + data.reply, "bot");
    }

    async function resetChat() {
      await fetch("/reset", { method: "POST" });
      chat.innerHTML = "";
      addMsg("Bot: Conversation memory cleared!", "bot");
    }

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMessage();
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return HTML_PAGE


@app.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict[str, str]:
    reply = bot.ask(req.message)
    return {"reply": reply}


@app.post("/reset")
def reset_endpoint() -> dict[str, str]:
    bot.reset()
    return {"status": "cleared"}