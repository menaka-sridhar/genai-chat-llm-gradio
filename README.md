## Development and Deployment of a 'Chat with LLM' Application Using the Gradio Blocks Framework

### AIM:
To design and deploy a "Chat with LLM" application by leveraging the Gradio Blocks UI framework to create an interactive interface for seamless user interaction with a large language model.

### PROBLEM STATEMENT:

To develop an interactive chatbot application using a Large Language Model (LLM) that allows users to enter messages and receive AI-generated responses. The application should maintain conversation history, support streaming responses, and provide advanced options such as system instructions, temperature adjustment, and maximum token settings.

### DESIGN STEPS:

## STEP 1: Import Libraries and Load API Key

Import the required Python libraries such as Gradio, Requests, and Text Generation. Load the Hugging Face API key and endpoint URL from the .env file.

## STEP 2: Configure the LLM Client

Connect to the Hugging Face Inference Endpoint using the API key and configure the client to generate responses from the language model.

## STEP 3: Create the Chatbot Interface

Define the chat prompt formatting function and response function. Use Gradio Blocks to create the chatbot interface with a message input, chat history, system instruction, temperature slider, and maximum token slider. Finally, launch the application.

### PROGRAM:
```
import os
import gradio as gr
from dotenv import load_dotenv
from text_generation import Client

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_API_FALCOM_BASE = os.getenv("HF_API_FALCOM_BASE")

if not HF_API_KEY:
    raise ValueError("HF_API_KEY is missing. Check your .env file.")

if not HF_API_FALCOM_BASE:
    raise ValueError("HF_API_FALCOM_BASE is missing. Check your .env file.")

print("Libraries imported successfully!")
print("Gradio Version:", gr.__version__)

client = Client(
    HF_API_FALCOM_BASE,
    headers={"Authorization": f"Bearer {HF_API_KEY}"},
    timeout=120
)

print("LLM client configured successfully!")

prompt = "Has mathematics been invented or discovered?"

response = client.generate(
    prompt,
    max_new_tokens=100
)

print("LLM Response:")
print(response.generated_text)


def format_chat_prompt(message, chat_history, instruction):

    prompt = f"System: {instruction}\n"

    for turn in chat_history:
        user_message, bot_message = turn

        prompt += (
            f"\nUser: {user_message}"
            f"\nAssistant: {bot_message}"
        )

    prompt += f"\nUser: {message}\nAssistant:"

    return prompt


def respond(message, chat_history, instruction,
            temperature, max_new_tokens):

    if not message.strip():
        yield "", chat_history
        return

    formatted_prompt = format_chat_prompt(
        message, chat_history, instruction
    )

    chat_history = chat_history + [[message, ""]]

    try:
        stream = client.generate_stream(
            formatted_prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            stop_sequences=["\nUser:", "<|endoftext|>"]
        )

        for response in stream:

            if response.token.special:
                continue

            text_token = response.token.text

            if text_token:
                chat_history[-1][1] += text_token
                yield "", chat_history

    except Exception as e:
        chat_history[-1][1] = "Error: " + str(e)
        yield "", chat_history


with gr.Blocks(title="Chat with LLM") as demo:

    gr.Markdown("# Chat with LLM")

    gr.Markdown(
        "Interact with a Large Language Model using Gradio."
    )

    chatbot = gr.Chatbot(
        height=350,
        label="Conversation",
        type="tuples"
    )

    msg = gr.Textbox(
        label="Enter your message",
        placeholder="Ask anything..."
    )

    with gr.Accordion("Advanced Options", open=False):

        system = gr.Textbox(
            label="System Instruction",
            lines=3,
            value="You are a helpful AI assistant. Give clear and accurate answers."
        )

        temperature = gr.Slider(
            label="Temperature",
            minimum=0.1,
            maximum=1.0,
            value=0.7,
            step=0.1
        )

        max_tokens = gr.Slider(
            label="Maximum New Tokens",
            minimum=1,
            maximum=1024,
            value=256,
            step=1
        )

    with gr.Row():

        submit_btn = gr.Button(
            "Submit",
            variant="primary"
        )

        clear_btn = gr.ClearButton(
            components=[msg, chatbot],
            value="Clear Chat"
        )

    submit_btn.click(
        fn=respond,
        inputs=[
            msg,
            chatbot,
            system,
            temperature,
            max_tokens
        ],
        outputs=[msg, chatbot]
    )

    msg.submit(
        fn=respond,
        inputs=[
            msg,
            chatbot,
            system,
            temperature,
            max_tokens
        ],
        outputs=[msg, chatbot]
    )

print("Gradio interface created successfully!")

gr.close_all()

demo.queue().launch(
    share=True,
    server_port=int(os.getenv("PORT4", "7861"))
)

```

### OUTPUT:

<img width="1920" height="1200" alt="image" src="https://github.com/user-attachments/assets/4aca46c3-5477-412b-b0d4-63d51a4bb61e" />
<img width="1920" height="1200" alt="image" src="https://github.com/user-attachments/assets/12759b4e-9ae1-4b34-936d-8ee781f009a3" />


### RESULT:

Thus, the Chat with LLM application was designed and deployed successfully using the Gradio Blocks framework and Hugging Face Large Language Model. The application enables interactive communication with an LLM and maintains conversation history with advanced configuration options.
