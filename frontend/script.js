
const API_BASE_URL = "http://127.0.0.1:8000";

// ========================================
// Upload Document
// ========================================

async function uploadDocument() {
    const fileInput = document.getElementById("fileInput");
    const uploadButton = document.getElementById("uploadButton");
    const uploadStatus = document.getElementById("uploadStatus");

    if (!fileInput.files.length) {
        uploadStatus.textContent = "Please select a PDF first.";
        return;
    }

    const file = fileInput.files[0];

    if (file.type !== "application/pdf") {
        uploadStatus.textContent = "Only PDF files are allowed.";
        return;
    }

    uploadButton.disabled = true;
    uploadButton.textContent = "Uploading...";
    uploadStatus.textContent = "Processing document...";

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch(
            `${API_BASE_URL}/documents/upload`,
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.detail || data.error || "Upload failed.");
        }

        uploadStatus.innerHTML = `
            <div class="upload-success">

                <div class="upload-success-heading">
                    <span class="success-icon">✓</span>
                    <strong>Document uploaded successfully!</strong>
                </div>

                <h3>${escapeHTML(data.filename)}</h3>

                <p>
                    Your document has been processed and added
                    to the knowledge base.
                </p>

                <div class="upload-stats">
                    <span>📄 ${data.pages} Pages</span>
                    <span>🧩 ${data.chunks} Chunks</span>
                    <span>🗄️ ${data.points_in_qdrant} Qdrant Points</span>
                </div>

            </div>
        `;

        fileInput.value = "";

    } catch (error) {
        console.error(error);
        uploadStatus.textContent = `Upload failed: ${error.message}`;

    } finally {
        uploadButton.disabled = false;
        uploadButton.textContent = "Upload PDF";
    }
}


// ========================================
// AI Chat - Groq + Qdrant
// ========================================

async function sendChatMessage() {
    const chatInput = document.getElementById("chatInput");
    const chatButton = document.getElementById("chatButton");
    const chatMessages = document.getElementById("chatMessages");
    const chatStatus = document.getElementById("chatStatus");

    const question = chatInput.value.trim();

    if (!question) {
        chatStatus.textContent = "Please enter a question.";
        return;
    }

    chatInput.value = "";
    chatButton.disabled = true;
    chatInput.disabled = true;

    // Remove welcome message on first question
    const welcome = chatMessages.querySelector(".chat-welcome");
    if (welcome) {
        welcome.remove();
    }

    // Display user question
    const userMessage = document.createElement("div");
    userMessage.className = "chat-message user-message";

    const userText = document.createElement("div");
    userText.className = "message-content";
    userText.textContent = question;

    userMessage.appendChild(userText);
    chatMessages.appendChild(userMessage);

    // Display loading indicator
    const loadingMessage = document.createElement("div");
    loadingMessage.className = "chat-message assistant-message";
    loadingMessage.textContent = "Searching documents and generating answer...";
    chatMessages.appendChild(loadingMessage);

    chatMessages.scrollTop = chatMessages.scrollHeight;
    chatStatus.textContent = "Processing your question...";

    try {
        const response = await fetch(
            `${API_BASE_URL}/chat`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    question: question
                })
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Chat request failed.");
        }

        loadingMessage.remove();

        displayChatResponse(data);

        chatStatus.textContent = "✓ Answer generated successfully.";

    } catch (error) {
        console.error(error);

        loadingMessage.textContent =
            `Unable to generate answer: ${error.message}`;

        chatStatus.textContent = "Request failed.";

    } finally {
        chatButton.disabled = false;
        chatInput.disabled = false;
        chatInput.focus();

        chatMessages.scrollTop = chatMessages.scrollHeight;
    }
}


// ========================================
// Display AI Answer and Sources
// ========================================

function displayChatResponse(data) {
    const chatMessages = document.getElementById("chatMessages");

    const assistantMessage = document.createElement("div");
    assistantMessage.className = "chat-message assistant-message";

    const heading = document.createElement("strong");
    heading.textContent = "AI Assistant";

    const answer = document.createElement("div");
    answer.className = "message-content answer-content";

    // Use textContent to prevent HTML injection.
    // Preserves the model's Markdown as readable plain text.
    answer.textContent = data.answer || "No answer was generated.";

    assistantMessage.appendChild(heading);
    assistantMessage.appendChild(answer);

    // Display source references
    if (data.sources && data.sources.length > 0) {
        const sourceSection = document.createElement("div");
        sourceSection.className = "source-section";

        const sourceHeading = document.createElement("strong");
        sourceHeading.textContent = "📚 Sources used";
        sourceSection.appendChild(sourceHeading);

        data.sources.forEach((source, index) => {
            const sourceItem = document.createElement("div");
            sourceItem.className = "source-item";

            const filename = document.createElement("span");
            filename.textContent =
                `${index + 1}. ${source.filename}`;

            const pages = document.createElement("span");
            pages.textContent = `Pages: ${source.pages}`;

            const score = document.createElement("span");
            score.textContent =
                `Similarity: ${Number(source.score).toFixed(4)}`;

            sourceItem.append(filename, pages, score);
            sourceSection.appendChild(sourceItem);
        });

        assistantMessage.appendChild(sourceSection);
    }

    chatMessages.appendChild(assistantMessage);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}


// ========================================
// Semantic Search
// ========================================

async function searchDocuments() {
    const questionInput = document.getElementById("questionInput");
    const topK = document.getElementById("topK");
    const searchButton = document.getElementById("searchButton");
    const searchStatus = document.getElementById("searchStatus");
    const resultsContainer = document.getElementById("results");
    const resultCount = document.getElementById("resultCount");

    const question = questionInput.value.trim();
    const k = parseInt(topK.value, 10);

    if (!question) {
        searchStatus.textContent = "Please enter a question.";
        return;
    }

    searchButton.disabled = true;
    searchButton.textContent = "Searching...";
    searchStatus.textContent = "Searching knowledge base...";

    try {
        const response = await fetch(
            `${API_BASE_URL}/search`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    question: question,
                    top_k: k
                })
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Search failed.");
        }

        displayResults(data.results);

        resultCount.textContent =
            `${data.results.length} results`;

        searchStatus.textContent = "✓ Search completed.";

    } catch (error) {
        console.error(error);

        resultsContainer.textContent = error.message;
        resultCount.textContent = "";
        searchStatus.textContent = "Search failed.";

    } finally {
        searchButton.disabled = false;
        searchButton.textContent = "Search";
    }
}


// ========================================
// Display Search Results
// ========================================

function displayResults(results) {
    const resultsContainer = document.getElementById("results");

    if (!results || results.length === 0) {
        resultsContainer.textContent = "No relevant information found.";
        return;
    }

    resultsContainer.innerHTML = results.map((result, index) => {
        const score = Number(result.score).toFixed(4);

        return `
            <div class="result-card">
                <div class="result-top">
                    <div>
                        <div class="result-document">
                            ${index + 1}. ${escapeHTML(result.filename)}
                        </div>

                        <div class="result-meta">
                            Pages: ${escapeHTML(result.pages)}
                            • Chunk: ${result.chunk_index}
                        </div>
                    </div>

                    <div class="score">
                        Similarity: ${score}
                    </div>
                </div>

                <div class="result-text">
                    ${escapeHTML(result.text)}
                </div>
            </div>
        `;
    }).join("");
}


// ========================================
// Enter Key Support
// ========================================

document.getElementById("chatInput").addEventListener(
    "keydown",
    function(event) {
        if (event.key === "Enter" && !event.isComposing) {
            event.preventDefault();

            if (!document.getElementById("chatButton").disabled) {
                sendChatMessage();
            }
        }
    }
);

document.getElementById("questionInput").addEventListener(
    "keydown",
    function(event) {
        if (event.key === "Enter" && !event.isComposing) {
            event.preventDefault();
            searchDocuments();
        }
    }
);


// ========================================
// Prevent HTML Injection
// ========================================

function escapeHTML(text) {
    const div = document.createElement("div");
    div.textContent = String(text ?? "");
    return div.innerHTML;
}
