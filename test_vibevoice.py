import torch
import librosa
import json
from pathlib import Path
from transformers import BitsAndBytesConfig
from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

print(f"CUDA: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

print("📥 Загружаем процессор...", flush=True)
processor = VibeVoiceASRProcessor.from_pretrained(
    "./data/model",
    language_model_pretrained_name="Qwen/Qwen2.5-7B"
)
print("✅ Процессор загружен", flush=True)

print("📥 Загружаем модель...", flush=True)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=dtype,
    bnb_4bit_quant_type="nf4",
)
model = VibeVoiceASRForConditionalGeneration.from_pretrained(
    "./data/model",
    quantization_config=quant_config,
    attn_implementation="sdpa",
    trust_remote_code=True,
    device_map=device
).eval()
print("✅ Модель загружена", flush=True)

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
        inputs = processor(
            audio=[audio], sampling_rate=16000,
            return_tensors="pt", padding=True, add_generation_prompt=True,
        )
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=32768, do_sample=False,
                pad_token_id=processor.pad_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        input_len = inputs["input_ids"].shape[1]
        gen_ids = output_ids[0, input_len:]
        text = processor.decode(gen_ids, skip_special_tokens=True)
        results[folder][wav.name] = text
        print(f"  → {text}", flush=True)

with open("results_vibevoice.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\n✅ Сохранено в results_vibevoice.json", flush=True)