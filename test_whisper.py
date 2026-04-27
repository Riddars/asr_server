import torch
import librosa
import json
from pathlib import Path
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

print(f"CUDA: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print("📥 Загружаем Whisper...", flush=True)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    "openai/whisper-large-v3",
    torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
).to(device).eval()
print("✅ Модель загружена", flush=True)

processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
print("✅ Процессор загружен", flush=True)

results = {}
for folder in ["clean", "noisy"]:
    print(f"\n{'='*60}", flush=True)
    print(f"📂 {folder}", flush=True)
    print(f"{'='*60}", flush=True)
    results[folder] = {}
    wav_files = sorted(Path(f"audio_files/{folder}").glob("*.wav"))
    for i, wav in enumerate(wav_files, 1):
        print(f"  [{i}/{len(wav_files)}] {wav.name}...", flush=True)
        audio, sr = librosa.load(str(wav), sr=16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(device=device, dtype=dtype) for k, v in inputs.items()}
        with torch.no_grad():
            ids = model.generate(inputs["input_features"], max_new_tokens=128, language="en")
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        results[folder][wav.name] = text
        print(f"  → {text}", flush=True)

with open("results_whisper.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\n✅ Сохранено в results_whisper.json", flush=True)