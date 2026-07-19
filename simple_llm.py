from langchain_groq import ChatGroq

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5,
    max_tokens=300
)

response = model.invoke("Write About Toronto")
print(response)