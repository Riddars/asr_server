import asyncio
import time
import torch
import librosa
import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

app = FastAPI(title="ASR Service")

# Глобальное состояние
current_model = None
current_processor = None
current_name = None
last_used = 0
MODEL_TIMEOUT = 300  # 5 минут
lock = asyncio.Lock()

async def load_model(name: str):
    global current_model, current_processor, current_name, last_used
    
    if current_name == name and current_model is not None:
        last_used = time.time()
        return
    
    async with lock:
        # Двойная проверка
        if current_name == name and current_model is not None:
            last_used = time.time()
            return
        
        # Выгружаем старую
        unload_model()
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"📥 Загружаем {name} на {device}...", flush=True)
        
        if name == "vibevoice":
            from transformers import BitsAndBytesConfig
            from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
            from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor
            
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            processor = VibeVoiceASRProcessor.from_pretrained(
                "./data/model", language_model_pretrained_name="Qwen/Qwen2.5-7B"
            )
            model = VibeVoiceASRForConditionalGeneration.from_pretrained(
                "./data/model",
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4"
                ),
                attn_implementation="sdpa", trust_remote_code=True, device_map=device
            ).eval()
        
        elif name == "whisper":
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                "openai/whisper-large-v3",
                torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
            ).to(device).eval()
            processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
        else:
            raise ValueError(f"Неизвестная модель: {name}")
        
        current_model = model
        current_processor = processor
        current_name = name
        last_used = time.time()
        print(f"✅ {name} загружена", flush=True)

def unload_model():
    global current_model, current_processor, current_name
    if current_model is not None:
        print(f"🗑️ Выгружаем {current_name}", flush=True)
        del current_model
        del current_processor
        current_model = None
        current_processor = None
        current_name = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

async def cleanup_task():
    while True:
        await asyncio.sleep(60)
        if current_model and time.time() - last_used > MODEL_TIMEOUT:
            async with lock:
                if current_model and time.time() - last_used > MODEL_TIMEOUT:
                    unload_model()

@app.on_event("startup")
async def startup():
    asyncio.create_task(cleanup_task())

@app.get("/models")
async def models():
    return {
        "models": [
            {"id": "vibevoice", "name": "VibeVoice ASR"},
            {"id": "whisper", "name": "Whisper Large v3"}
        ],
        "current": current_name,
        "loaded": current_model is not None
    }

@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Query("whisper")
):
    await load_model(model)
    
    # Сохраняем файл
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    
    try:
        audio, sr = librosa.load(tmp_path, sr=16000)
        
        if model == "vibevoice":
            device = next(current_model.parameters()).device
            inputs = current_processor(
                audio=[audio], sampling_rate=16000,
                return_tensors="pt", padding=True, add_generation_prompt=True,
            )
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            with torch.no_grad():
                output_ids = current_model.generate(
                    **inputs, max_new_tokens=32768, do_sample=False,
                    pad_token_id=current_processor.pad_id,
                    eos_token_id=current_processor.tokenizer.eos_token_id,
                )
            input_len = inputs["input_ids"].shape[1]
            text = current_processor.decode(output_ids[0, input_len:], skip_special_tokens=True)
        else:
            device = next(current_model.parameters()).device
            dtype = next(current_model.parameters()).dtype
            inputs = current_processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(device=device, dtype=dtype) for k, v in inputs.items()}
            with torch.no_grad():
                ids = current_model.generate(inputs["input_features"], max_new_tokens=128, language="en")
            text = current_processor.batch_decode(ids, skip_special_tokens=True)[0]
        
        return {"text": text, "model": model}
    finally:
        Path(tmp_path).unlink()

@app.websocket("/stream")
async def stream(ws: WebSocket, model: str = "whisper"):
    await ws.accept()
    await load_model(model)
    
    try:
        while True:
            # Получаем chunk аудио (байты)
            data = await ws.receive_bytes()
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            
            try:
                audio, sr = librosa.load(tmp_path, sr=16000)
                
                if model == "vibevoice":
                    device = next(current_model.parameters()).device
                    inputs = current_processor(
                        audio=[audio], sampling_rate=16000,
                        return_tensors="pt", padding=True, add_generation_prompt=True,
                    )
                    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                    with torch.no_grad():
                        output_ids = current_model.generate(
                            **inputs, max_new_tokens=32768, do_sample=False,
                            pad_token_id=current_processor.pad_id,
                            eos_token_id=current_processor.tokenizer.eos_token_id,
                        )
                    input_len = inputs["input_ids"].shape[1]
                    text = current_processor.decode(output_ids[0, input_len:], skip_special_tokens=True)
                else:
                    device = next(current_model.parameters()).device
                    dtype = next(current_model.parameters()).dtype
                    inputs = current_processor(audio, sampling_rate=16000, return_tensors="pt")
                    inputs = {k: v.to(device=device, dtype=dtype) for k, v in inputs.items()}
                    with torch.no_grad():
                        ids = current_model.generate(inputs["input_features"], max_new_tokens=128, language="en")
                    text = current_processor.batch_decode(ids, skip_special_tokens=True)[0]
                
                await ws.send_json({"text": text})
            finally:
                Path(tmp_path).unlink()
    except WebSocketDisconnect:
        pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
