const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const loadingIndicator = document.getElementById("loading-indicator");
const errorBanner = document.getElementById("error-banner");

const pdfInput = document.getElementById("pdf-input");
const dropZone = document.getElementById("drop-zone");
const addNewBtn = document.getElementById("add-new-btn");
const uploadStatus = document.getElementById("upload-status");
const docsList = document.getElementById("docs-list");
const conversationList = document.getElementById("conversation-list");
const mobileToggleBtn = document.getElementById("mobile-toggle-btn");
const historyBtn = document.getElementById("history-btn");
const historyModal = document.getElementById("history-modal");
const historyBackdrop = document.getElementById("history-backdrop");
const historyCloseBtn = document.getElementById("history-close-btn");
const historySearch = document.getElementById("history-search");
const historyGroups = document.getElementById("history-groups");

const WELCOME_MESSAGE =
    "Hello! Upload a document on the left or ask me anything—your conversations are saved in SQLite.";
const SUPPORTED_EXTENSIONS = new Set([
    ".pdf", ".docx", ".pptx", ".txt", ".md", ".py",
    ".json", ".csv", ".html", ".css", ".js", ".yml", ".yaml",
]);

let conversations = [];
let activeConversationId = null;

function formatTime(isoString) {
    if (!isoString) return "Just now";
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "Just now";
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function getFileExtension(filename) {
    const idx = filename.lastIndexOf(".");
    return idx === -1 ? "" : filename.slice(idx).toLowerCase();
}

function getActiveConversation() {
    return conversations.find((c) => c.id === activeConversationId) || null;
}

// ===== CONVERSATIONS (SQLite via /conversations API) =====
async function loadConversationsFromServer() {
    try {
        const response = await fetch("/conversations");
        if (!response.ok) {
            showError("Could not load chat history from the database.");
            return;
        }
        const rows = await response.json();
        conversations = Array.isArray(rows)
            ? rows.map((c) => ({
                  id: c.id,
                  title: c.title,
                  updatedAt: c.updated_at,
                  messages: [],
              }))
            : [];

        if (conversations.length === 0) {
            await createConversation();
            return;
        }

        await selectConversation(conversations[0].id);
    } catch {
        showError("Could not reach the server. Make sure FastAPI is running.");
    }
}

async function createConversation() {
    clearError();
    try {
        const response = await fetch("/conversations", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: "New Chat" }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
            showError(data.detail || "Could not create a new conversation.");
            return;
        }

        const newConv = {
            id: data.id,
            title: data.title,
            updatedAt: data.updated_at,
            messages: [],
        };
        conversations.unshift(newConv);
        activeConversationId = newConv.id;
        renderConversationList();
        renderActiveMessages();
        messageInput.focus();
    } catch {
        showError("Could not reach the server to create a conversation.");
    }
}

async function selectConversation(id) {
    clearError();
    try {
        const response = await fetch(`/conversations/${id}`);
        if (!response.ok) {
            showError("Could not load selected conversation.");
            return;
        }
        const data = await response.json();
        activeConversationId = data.id;

        const target = conversations.find((c) => c.id === data.id);
        const mappedMessages = Array.isArray(data.messages)
            ? data.messages.map((m) => ({
                  role: m.role,
                  text: m.content,
                  sources: [],
                  timestamp: m.created_at,
              }))
            : [];

        if (target) {
            target.title = data.title;
            target.updatedAt = data.updated_at;
            target.messages = mappedMessages;
        }

        renderConversationList();
        renderActiveMessages();
        messageInput.focus();
    } catch {
        showError("Could not reach the server to load messages.");
    }
}

async function deleteConversation(id) {
    clearError();
    try {
        const response = await fetch(`/conversations/${id}`, { method: "DELETE" });
        if (!response.ok) {
            showError("Could not delete conversation.");
            return;
        }
        conversations = conversations.filter((c) => c.id !== id);
        if (conversations.length === 0) {
            await createConversation();
            return;
        }
        if (activeConversationId === id) {
            await selectConversation(conversations[0].id);
            return;
        }
        renderConversationList();
    } catch {
        showError("Could not reach the server to delete conversation.");
    }
}

function renderConversationList() {
    conversationList.innerHTML = "";
    conversations.forEach((conv) => {
        const li = document.createElement("li");
        li.className = `conv-item${conv.id === activeConversationId ? " active" : ""}`;

        const titleSpan = document.createElement("span");
        titleSpan.className = "conv-title";
        titleSpan.textContent = conv.title;
        titleSpan.title = conv.title;
        li.appendChild(titleSpan);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "conv-delete-btn";
        delBtn.title = "Delete conversation";
        delBtn.textContent = "×";
        delBtn.addEventListener("click", (event) => {
            event.stopPropagation();
            deleteConversation(conv.id);
        });
        li.appendChild(delBtn);

        li.addEventListener("click", () => selectConversation(conv.id));
        conversationList.appendChild(li);
    });
}

function appendMessageElement(role, text, sources = [], timeLabel = "Just now") {
    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = `msg-avatar ${role === "user" ? "user" : "ai"}`;
    avatar.textContent = role === "user" ? "U" : "AI";
    row.appendChild(avatar);

    const body = document.createElement("div");
    body.className = "msg-body";

    const bubble = document.createElement("div");
    bubble.className = `message ${role}`;

    const textEl = document.createElement("div");
    textEl.textContent = text;
    bubble.appendChild(textEl);

    if (role === "assistant" && Array.isArray(sources) && sources.length > 0) {
        const sourcesEl = document.createElement("div");
        sourcesEl.className = "sources";
        sourcesEl.textContent = `Sources: ${sources.join(", ")}`;
        bubble.appendChild(sourcesEl);
    }

    body.appendChild(bubble);

    const timeEl = document.createElement("span");
    timeEl.className = "msg-time";
    timeEl.textContent = timeLabel;
    body.appendChild(timeEl);

    row.appendChild(body);
    chatMessages.appendChild(row);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function renderActiveMessages() {
    chatMessages.innerHTML = "";
    const conv = getActiveConversation();
    if (!conv || conv.messages.length === 0) {
        appendMessageElement("assistant", WELCOME_MESSAGE, [], "Just now");
        return;
    }

    conv.messages.forEach((msg) => {
        const uiRole = msg.role === "model" ? "assistant" : msg.role;
        appendMessageElement(
            uiRole,
            msg.text,
            msg.sources || [],
            formatTime(msg.timestamp)
        );
    });
}

function setLoading(isLoading) {
    loadingIndicator.classList.toggle("hidden", !isLoading);
    messageInput.disabled = isLoading;
    sendBtn.disabled = isLoading;
    newChatBtn.disabled = isLoading;
    addNewBtn.disabled = isLoading;
}

function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
}

function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
}

function showUploadStatus(message, isSuccess = false) {
    uploadStatus.textContent = message;
    uploadStatus.classList.toggle("success", isSuccess);
    uploadStatus.classList.remove("hidden");
}

function autoResizeInput() {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 110)}px`;
}

// ===== KNOWLEDGE BASE DOCUMENTS TABLE (SQLite via /documents API) =====
async function refreshDocuments() {
    try {
        const response = await fetch("/documents");
        if (!response.ok) return;

        const data = await response.json();
        const items = Array.isArray(data.items) ? data.items : [];
        docsList.innerHTML = "";

        if (items.length === 0) {
            const emptyEl = document.createElement("div");
            emptyEl.className = "docs-empty";
            emptyEl.textContent = "No documents uploaded yet. Drop a file above to start.";
            docsList.appendChild(emptyEl);
            return;
        }

        items.forEach((doc) => {
            const row = document.createElement("div");
            row.className = "doc-row";

            const nameCell = document.createElement("div");
            nameCell.className = "doc-name-cell";

            const icon = document.createElement("span");
            icon.className = "doc-file-icon";
            const extLabel = (doc.file_type || getFileExtension(doc.filename))
                .replace(".", "")
                .toUpperCase();
            icon.textContent = extLabel || "DOC";
            nameCell.appendChild(icon);

            const nameEl = document.createElement("span");
            nameEl.className = "doc-file-name";
            nameEl.textContent = doc.filename;
            nameEl.title = doc.filename;
            nameCell.appendChild(nameEl);
            row.appendChild(nameCell);

            const isProcessed = doc.processing_status === "processed";
            const badge = document.createElement("span");
            badge.className = `doc-status-badge ${isProcessed ? "indexed" : "unindexed"}`;
            badge.textContent =
                doc.processing_status === "processed"
                    ? "Indexed"
                    : doc.processing_status === "failed"
                    ? "Failed"
                    : "Uploaded";
            row.appendChild(badge);

            const addedEl = document.createElement("span");
            addedEl.className = "doc-added";
            addedEl.textContent = formatTime(doc.created_at);
            row.appendChild(addedEl);

            const deleteBtn = document.createElement("button");
            deleteBtn.type = "button";
            deleteBtn.className = "doc-delete-btn";
            deleteBtn.textContent = "Delete";
            deleteBtn.addEventListener("click", () => deleteDocument(doc.filename));
            row.appendChild(deleteBtn);

            docsList.appendChild(row);
        });
    } catch {
        // Ignore transient status refresh errors
    }
}

async function deleteDocument(filename) {
    clearError();
    try {
        const response = await fetch(`/documents/${encodeURIComponent(filename)}`, {
            method: "DELETE",
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
            showError(data.detail || `Could not remove ${filename}.`);
            return;
        }
        showUploadStatus(`Removed: ${filename}`, false);
        await refreshDocuments();
    } catch {
        showError("Could not reach the server to remove the file.");
    }
}

async function uploadDocumentFile(file) {
    if (!file) return;

    const ext = getFileExtension(file.name);
    if (!SUPPORTED_EXTENSIONS.has(ext)) {
        showError(`Unsupported file type '${ext || "unknown"}'.`);
        return;
    }

    clearError();
    showUploadStatus(`Uploading & indexing ${file.name}... (this may take a moment)`, false);
    addNewBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/upload", {
            method: "POST",
            body: formData,
        });

        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
            uploadStatus.classList.add("hidden");
            showError(data.detail || `Upload failed (${response.status}).`);
            return;
        }

        const chunkCount = data.chunks_indexed ?? data.chunks_stored ?? 0;
        showUploadStatus(`Ready! Indexed ${data.filename} (${chunkCount} chunks).`, true);
        await refreshDocuments();
    } catch {
        uploadStatus.classList.add("hidden");
        showError("Could not reach the server to upload the file.");
    } finally {
        addNewBtn.disabled = false;
        pdfInput.value = "";
    }
}

// ===== UPLOAD EVENTS =====
dropZone.addEventListener("click", () => pdfInput.click());
addNewBtn.addEventListener("click", () => pdfInput.click());
dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        pdfInput.click();
    }
});

dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
    uploadDocumentFile(event.dataTransfer.files[0]);
});

pdfInput.addEventListener("change", () => {
    uploadDocumentFile(pdfInput.files[0]);
});

// ===== CHAT SUBMIT =====
chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();

    const message = messageInput.value.trim();
    if (!message) return;

    if (!getActiveConversation()) {
        await createConversation();
    }
    const activeConv = getActiveConversation();
    const nowIso = new Date().toISOString();

    appendMessageElement("user", message, [], formatTime(nowIso));
    messageInput.value = "";
    autoResizeInput();
    setLoading(true);

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message,
                conversation_id: activeConv ? activeConv.id : null,
            }),
        });

        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
            showError(data.detail || `Request failed with status ${response.status}.`);
            return;
        }

        const replyIso = new Date().toISOString();
        const replyText = data.reply ?? data.answer ?? "";
        const sources = data.sources || [];
        appendMessageElement("assistant", replyText, sources, formatTime(replyIso));

        if (activeConv) {
            if (activeConv.messages.length === 0 && (activeConv.title === "New Chat" || activeConv.title === "New Conversation")) {
                activeConv.title = message.length > 40 ? `${message.slice(0, 40)}...` : message;
            }
            activeConv.messages.push({ role: "user", text: message, timestamp: nowIso });
            activeConv.messages.push({ role: "assistant", text: replyText, sources, timestamp: replyIso });
            activeConv.updatedAt = replyIso;

            conversations.sort((a, b) => new Date(b.updatedAt) - new Date(a.updatedAt));
            renderConversationList();
        }
    } catch {
        showError("Could not reach the server. Make sure FastAPI is running.");
    } finally {
        setLoading(false);
        messageInput.focus();
    }
});

messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        chatForm.requestSubmit();
    }
});

messageInput.addEventListener("input", autoResizeInput);
newChatBtn.addEventListener("click", createConversation);

mobileToggleBtn.addEventListener("click", () => {
    document.querySelector(".knowledge-panel").scrollIntoView({ behavior: "smooth" });
});

// ===== HISTORY DRAWER =====
function formatRelativeTime(isoString) {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "Just now";
    const diffMs = Date.now() - date.getTime();
    const diffSec = Math.floor(diffMs / 1000);
    const diffMin = Math.floor(diffSec / 60);
    const diffHr = Math.floor(diffMin / 60);
    const diffDays = Math.floor(diffHr / 24);

    if (diffSec < 60) return "Just now";
    if (diffMin < 60) return `${diffMin}m ago`;
    if (diffHr < 24) return `${diffHr}h ago`;
    if (diffDays === 1) return "1 day ago";
    return `${diffDays} days ago`;
}

function getHistoryGroup(isoString) {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "Today";
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const startOfItem = new Date(date.getFullYear(), date.getMonth(), date.getDate());
    const dayDiff = Math.round((startOfToday - startOfItem) / (1000 * 60 * 60 * 24));

    if (dayDiff <= 0) return "Today";
    if (dayDiff === 1) return "Yesterday";
    if (dayDiff <= 7) return "Previous 7 Days";
    return "Older";
}

function renderHistoryModal(filterText = "") {
    historyGroups.innerHTML = "";
    const query = filterText.trim().toLowerCase();

    const sorted = [...conversations].sort(
        (a, b) => new Date(b.updatedAt) - new Date(a.updatedAt)
    );

    const filtered = query
        ? sorted.filter(
              (conv) =>
                  conv.title.toLowerCase().includes(query) ||
                  conv.messages.some((m) => m.text.toLowerCase().includes(query))
          )
        : sorted;

    if (filtered.length === 0) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = "No matching conversations.";
        historyGroups.appendChild(empty);
        return;
    }

    const groupOrder = ["Today", "Yesterday", "Previous 7 Days", "Older"];
    const buckets = { Today: [], Yesterday: [], "Previous 7 Days": [], Older: [] };

    filtered.forEach((conv) => {
        buckets[getHistoryGroup(conv.updatedAt)].push(conv);
    });

    groupOrder.forEach((groupName) => {
        const items = buckets[groupName];
        if (items.length === 0) return;

        const section = document.createElement("div");
        const label = document.createElement("p");
        label.className = "history-group-label";
        label.textContent = groupName;
        section.appendChild(label);

        items.forEach((conv) => {
            const row = document.createElement("div");
            row.className = `history-row${conv.id === activeConversationId ? " active" : ""}`;

            const main = document.createElement("div");
            main.className = "history-row-main";

            const title = document.createElement("div");
            title.className = "history-row-title";
            title.textContent = conv.title;
            main.appendChild(title);

            const meta = document.createElement("div");
            meta.className = "history-row-meta";
            meta.textContent = formatRelativeTime(conv.updatedAt);
            main.appendChild(meta);

            row.appendChild(main);

            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "conv-delete-btn";
            delBtn.style.opacity = "1";
            delBtn.title = "Delete conversation";
            delBtn.textContent = "×";
            delBtn.addEventListener("click", async (event) => {
                event.stopPropagation();
                await deleteConversation(conv.id);
                renderHistoryModal(historySearch.value);
            });
            row.appendChild(delBtn);

            row.addEventListener("click", async () => {
                await selectConversation(conv.id);
                closeHistoryModal();
            });

            section.appendChild(row);
        });

        historyGroups.appendChild(section);
    });
}

function openHistoryModal() {
    historySearch.value = "";
    renderHistoryModal("");
    historyModal.classList.remove("hidden");
    historySearch.focus();
}

function closeHistoryModal() {
    historyModal.classList.add("hidden");
}

historyBtn.addEventListener("click", openHistoryModal);
historyCloseBtn.addEventListener("click", closeHistoryModal);
historyBackdrop.addEventListener("click", closeHistoryModal);
historySearch.addEventListener("input", () => renderHistoryModal(historySearch.value));

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !historyModal.classList.contains("hidden")) {
        closeHistoryModal();
    }
});

// ===== INIT =====
loadConversationsFromServer();
refreshDocuments();
