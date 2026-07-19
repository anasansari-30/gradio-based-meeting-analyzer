import requests

url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/hTqGqoC-LrW6S79HjuJUkg/trimmed-02.wav"

response = requests.get(url)

audio_file_path = "sample_meeting.wav"

if response.status_code == 200:
    with open(audio_file_path, "wb") as file:
        file.write(response.content)
        print("Download successfull")
else:
    print("Download Failed")

import torch
from transformers import pipeline

# Initialize the Speech to Text Pipeline
pipe= pipeline(
    task="automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,
)

# Define the path to the audio file that needs 
sample = 'sample_meeting.wav'

# perform Speech Recognition on the audio file:
prediction = pipe(sample,batch_size =8)["text"]
print(prediction)








