from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from llama_index.core import VectorStoreIndex, Document
from dotenv import load_dotenv
from telegram import Update
import pandas as pd
import chromadb
import openai
import time
import os

load_dotenv()
openai.api_key = os.getenv('OPENAI_API_KEY')
telegram_bot_token = os.getenv('TELEGRAM_BOT_TOKEN')

file_path = 'merged_data_test_task.xlsx'
df = pd.read_excel(file_path)

relevant_columns = ['Brand', 'Model', 'Locations', 'Contact person', 'if 1-3 days\\ euro per day']
df_processed = df[relevant_columns].rename(columns={
    'if 1-3 days\\ euro per day': 'Price per day for 1-3 days',
    'Locations': 'Location'
})

# Create documents for the vector store index
documents = [
    Document(text=f"Brand: {row['Brand']}, Model: {row['Model']}, Location: {row['Location']}, "
                  f"Price per day for 1-3 days: {row['Price per day for 1-3 days']}, Contact person: {row['Contact person']}")
    for _, row in df_processed.iterrows()
]

# Create a vector store index
index = VectorStoreIndex.from_documents(documents)

# Initialize Chroma client and collection
client = chromadb.Client()
collection = client.create_collection("chatbot_context", get_or_create=True)

def add_context_to_chroma(user_input, response):
    document_id = f"doc_{int(time.time() * 1000)}"  # Unique ID with timestamp
    document = f"User Input: {user_input} Response: {response}"
    collection.add(documents=[document], ids=[document_id])

def retrieve_context_from_chroma(query, num_results=25):
    return collection.search(query, n=num_results)

chat_history = []

# /start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    welcome_message = (
        "Welcome to the Car Rental Chatbot! You can ask questions about available rental cars by brand, model, "
        "and location.\nExamples:\n- 'What offroad cars are available in Spain?'\n- 'What are prices on them?'\nType '/clear' to "
        "clear the chat history and start a new session.\nType 'exit' to end the chat."
    )
    await update.message.reply_text(welcome_message)

# /clear
async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global chat_history
    chat_history = []
    await update.message.reply_text("Chat history cleared. Start a new session with /start.")

# Message handler
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global chat_history
    user_input = update.message.text

    if user_input.lower() == 'exit':
        await update.message.reply_text("Goodbye!")
        return

    # Append the new input to the chat history
    chat_history.append(f"You: {user_input}")
    relevant_context = " ".join(chat_history[-5:])
    query_text = f"{user_input} {relevant_context}"

    # Query LlamaIndex
    query_engine = index.as_query_engine(num_results=100)  # Number of results to return
    response = query_engine.query(query_text)

    response_message = ""
    if response.response:
        response_texts = response.response.split('\n')
        response_message = "\n".join(response_texts[:50])  # Limit to the top n results
    else:
        response_message = "I'm sorry, I couldn't find any relevant information to provide a response to your query."

    add_context_to_chroma(user_input, response_message)

    chat_history.append(f"Chatbot: {response_message}")
    await update.message.reply_text(response_message)

def main() -> None:
    application = Application.builder().token(telegram_bot_token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("clear", clear))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("Bot is starting...")
    print(f"Click the link to use the bot: https://web.telegram.org/k/#@carrrnt_bot")
    application.run_polling()

if __name__ == '__main__':
    main()
