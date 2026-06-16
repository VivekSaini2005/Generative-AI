import speech_recognition as sr

def main():

    with sr.Microphone() as source:
        r = sr.Recognizer() # Speech to Text

        r.adjust_for_ambient_noise(source) # Adjust for ambient noise
        r.pause_threshold = 2              # Pause threshold for speech recognition

        print("Speak Something...")
        audio = r.listen(source)           # Listen for audio input

        print("Processing Audio... (STT)")
        stt = r.recognize_google(audio)     # Convert audio to text using Google's speech recognition

        print("You Said :",stt)

main()

