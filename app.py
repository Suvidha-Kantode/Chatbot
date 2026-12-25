import io
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document
from pptx import Presentation

from chatbot import ChatBot

load_dotenv()

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".json", ".csv",
    ".html", ".css", ".js", ".yml", ".yaml",
}
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules"}
MAX_TOTAL_CHARS = 120000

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


def extract_text(filename: str, raw: bytes) -> str:
    lower = filename.lower()
    try:
        if lower.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if lower.endswith(".docx"):
            doc = Document(io.BytesIO(raw))
            return "\n".join(p.text for p in doc.paragraphs if p.text).strip()
        if lower.endswith(".pptx"):
            prs = Presentation(io.BytesIO(raw))
            texts = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        texts.append(shape.text)
            return "\n".join(texts).strip()
        if any(lower.endswith(ext) for ext in TEXT_EXTENSIONS):
            return raw.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""
    return ""


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AI Chatbot</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; background: #f5f7fb; }
    h2 { color: #222; }
    .upload-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px; background: #fff; padding: 10px 12px; border: 1px solid #ddd; border-radius: 8px; }
    #uploadStatus { font-size: 13px; color: #444; width: 100%; }
    #chat { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 16px; height: 400px; overflow-y: auto; margin-bottom: 12px; }
    .msg { margin: 8px 0; padding: 8px 12px; border-radius: 6px; white-space: pre-wrap; }
    .user { background: #e3f2fd; text-align: right; }
    .bot { background: #f1f3f4; }
    .row { display: flex; gap: 8px; }
    input[type="text"] { flex: 1; padding: 10px; font-size: 15px; border: 1px solid #ccc; border-radius: 6px; }
    button { padding: 10px 16px; font-size: 15px; border: none; border-radius: 6px; cursor: pointer; background: #1a73e8; color: #fff; }
    button.reset { background: #5f6368; }
    button.upload { background: #0f9d58; }
  </style>
</head>
<body>
  <h2>AI Chatbot</h2>
  <div class="upload-bar">
    <input id="fileInput" type="file" multiple />
    <button class="upload" onclick="uploadItems('fileInput')">Upload Files</button>
    <input id="folderInput" type="file" webkitdirectory directory multiple />
    <button class="upload" onclick="uploadItems('folderInput')">Upload Folder</button>
    <span id="uploadStatus"></span>
  </div>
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

    async function uploadItems(inputId) {
      const files = document.getElementById(inputId).files;
      const status = document.getElementById("uploadStatus");
      if (!files.length) {
        status.textContent = "Please choose file(s) or a folder first.";
        return;
      }
      status.textContent = "Uploading...";
      const formData = new FormData();
      for (const f of files) {
        formData.append("files", f, f.webkitRelativePath || f.name);
      }
      const res = await fetch("/upload-folder", { method: "POST", body: formData });
      const data = await res.json();
      status.textContent = data.message;
      addMsg("Bot: " + data.message + " Ask me anything about these files!", "bot");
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


@app.post("/upload-folder")
async def upload_folder(files: list[UploadFile] = File(...)) -> dict[str, str | int]:
    loaded_files: list[str] = []
    skipped_files: list[str] = []
    chunks: list[str] = []
    total_chars = 0

    for file in files:
        filename = file.filename or ""
        parts = set(filename.replace("\\", "/").split("/"))
        if parts & SKIP_DIRS:
            continue

        raw = await file.read()
        text = extract_text(filename, raw)
        if not text:
            skipped_files.append(filename)
            continue

        if total_chars >= MAX_TOTAL_CHARS:
            skipped_files.append(f"{filename} (size limit)")
            continue

        if total_chars + len(text) > MAX_TOTAL_CHARS:
            text = text[: MAX_TOTAL_CHARS - total_chars]

        chunks.append(f"--- FILE: {filename} ---\n{text}")
        loaded_files.append(filename)
        total_chars += len(text)

    bot.set_documents("\n\n".join(chunks))
    msg = f"Loaded {len(loaded_files)} file(s)."
    if skipped_files:
        msg += f" Skipped {len(skipped_files)}: {', '.join(skipped_files)}"
    return {"count": len(loaded_files), "message": msg}


@app.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict[str, str]:
    reply = bot.ask(req.message)
    return {"reply": reply}


@app.post("/reset")
def reset_endpoint() -> dict[str, str]:
    bot.reset()
    return {"status": "cleared"}