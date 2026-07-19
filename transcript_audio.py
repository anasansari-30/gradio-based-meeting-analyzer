import torch
from transformers import pipeline
import gradio as gr

def audio_to_speech(audio_file):
    pipe = pipeline(
        task="automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30
    )

    sample = audio_file

    output = pipe(sample,batch_size=8)["text"]

    return output

# Setup Gradio interace:

audio_input = gr.Audio(sources="upload",type="filepath")

output_text = gr.Textbox(label="Output Summary", lines = 5)

# Create the Gradio interface with functions, inp[uts, and output:
iface = gr.Interface(fn=audio_to_speech,
                     inputs=audio_input,
                     outputs=output_text,
                     title="Audio_Transcription App",
                     description="Upload the audio file")

# Launch the gradio App:
iface.launch()
