import whisper
from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

print("Скачиваю Whisper...")
whisper.load_model("large-v3")
print("Whisper скачан!\n")

print("Скачиваю VibeVoice (это может занять пару минут)...")
VibeVoiceASRProcessor.from_pretrained(
    "microsoft/VibeVoice-ASR",
    language_model_pretrained_name="Qwen/Qwen2.5-7B",
    cache_dir="./models/vibevoice"
)
print("VibeVoice скачан!")