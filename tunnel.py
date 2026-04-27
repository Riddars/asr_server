import asyncio, json, base64, httpx, websockets

# Замени на адрес Никиты когда он его даст
NIKITA_URL = "ws://НИКИТА_IP:8001/ws/itmo"
LOCAL_URL = "http://localhost:8000"

async def main():
    async with httpx.AsyncClient(timeout=120) as http:
        while True:
            try:
                async with websockets.connect(NIKITA_URL) as ws:
                    print("✅ Подключено к Никите", flush=True)
                    async for msg in ws:
                        data = json.loads(msg)
                        req_id = data["request_id"]
                        audio = base64.b64decode(data["audio"])
                        resp = await http.post(
                            f"{LOCAL_URL}/transcribe?model={data['model']}",
                            files={"file": ("a.wav", audio)}
                        )
                        result = resp.json()
                        result["request_id"] = req_id
                        await ws.send(json.dumps(result))
            except Exception as e:
                print(f"❌ {e}, переподключение через 5с...", flush=True)
                await asyncio.sleep(5)

asyncio.run(main())
