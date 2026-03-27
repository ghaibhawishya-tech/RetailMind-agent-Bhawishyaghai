# Retail Intelligence Assistant (v3.1)

A powerful, conversational AI assistant for e-commerce fashion brands. It uses a LangChain-based agent architecture to route queries to specialized data tools, providing insights on inventory, pricing, and reviews.

## 🚀 Key Improvements (Latest)
- **Model Upgrade**: Now using `gemini-3.1-pro-preview` for high accuracy and reliable tool calling.
- **Native UI**: Refactored with Streamlit's native `st.chat_message` for a clean, stable chat interface.
- **Performance**: Intelligence Briefing is now cached with `@st.cache_data`, reducing boilerplate loading time.
- **Direct History rendering**: Fixed chat persistence to ensure previous messages remain visible during the session.

## 🛠️ Tech Stack
- **UI**: Streamlit
- **Agent Orchestration**: LangChain (Legacy components via `langchain-classic`)
- **LLM**: Google Gemini 3.1 Pro Preview
- **Data**: Pandas (CSV-based inventory & reviews)

## 📋 Setup Instructions

1. **Clone the repository**
2. **Setup a virtual environment:**
    ```bash
    python -m venv .venv
    .\.venv\Scripts\activate  # Windows
    # source .venv/bin/activate  # Mac/Linux
    ```
3. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4. **Configure Environment:**
    - Create a `.env` file in the root directory.
    - Set your API key:
      ```env
      GOOGLE_API_KEY=your_api_key_here
      ```
5. **Run the Application:**
    - Start the Streamlit app:
      ```bash
      streamlit run app.py
      ```

## 📂 Tools & Capabilities
The agent automatically routes your questions to:
- **Inventory Health**: Real-time stock alerts and replenishment dates.
- **Pricing Analysis**: Margin calculations and price comparisons.
- **Review Insights**: AI summarization of product reviews.
- **Catalog Search**: Finding products by name or category.
- **General Inquiries**: Handling basic greetings and brand questions.

## 📤 How to Push to GitHub

Follow these steps to upload your project to a new GitHub repository:

1. **Initialize Git** (if not already done):
   ```powershell
   git init
   ```
2. **Add Files**:
   ```powershell
   git add .
   ```
3. **Commit Changes**:
   ```powershell
   git commit -m "Initial commit: Retail Intelligence Assistant v3.1 with Gemini 3.1 Pro"
   ```
4. **Create a Remote**:
   - Create a new repo on GitHub.com (do not initialize with README).
   - Add the remote (replace URL with your repo link):
   ```powershell
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   ```
5. **Push to Main**:
   ```powershell
   git branch -M main
   git push -u origin main
   ```
