################### Import Libraries ###################

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

################### Streamlit UI ###################

st.title("🤖 AskBuddy – AI QnA Bot")
st.markdown("My QnA Bot with LangChain and Google Gemini!")

################### Initialize Session ###################

if "messages" not in st.session_state:
    st.session_state.messages = []

################### Display Chat History ###################

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

################### User Input ###################

query = st.chat_input("Ask anything?")

if query:

    # Handle exit commands
    if query.lower().strip() in ["exit", "quit", "bye"]:
        with st.chat_message("user"):
                    st.markdown(query)
        with st.chat_message("assistant"):
            st.markdown("Thanks for using AskBuddy. Have a great day! 👋")
    else:
        # Save user message
        st.session_state.messages.append({
            "role": "user",
            "content": query
        })
        # Display user message
        with st.chat_message("user"):
            st.markdown(query)
        ################### Build LLM Memory ###################
        memory = []
        for message in st.session_state.messages:
            if message["role"] == "user":
                memory.append(
                    HumanMessage(content=message["content"])
                )
            elif message["role"] == "assistant":
                memory.append(
                    AIMessage(content=message["content"])
                )
        ################### Call Gemini ###################
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = llm.invoke(memory)
                    st.markdown(response.content)
                    # Save AI response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.content
                    })
                except Exception as e:
                    st.error(f"Unable to get response: {e}")


#### Command to run over terminal                       python -m streamlit run "apps/1_qna_bot.py"
#### Command to Install pacakage over terminal          pip install -r .\requirements.txt
#### Command to Install pacakage over terminal Virtual  python -m pip install streamlit langchain langchain-google-genai python-dotenv
