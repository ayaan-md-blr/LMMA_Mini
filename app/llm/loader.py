import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "phi3:mini"

def generate_response(prompt: str) -> str:
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            headers={
                "Content-Type": "application/json"
            },
            timeout=360
        )

        print("STATUS CODE:", response.status_code)
        print("RESPONSE TEXT:", response.text)

        response.raise_for_status()

        return response.json().get("response", "")

    except requests.exceptions.ConnectionError as e:
        print("❌ CONNECTION ERROR:", e)
        raise Exception("Cannot connect to Ollama. Is it running?")

    except requests.exceptions.Timeout:
        print("❌ TIMEOUT ERROR")
        raise Exception("Ollama request timed out")

    except Exception as e:
        print("❌ OTHER ERROR:", e)
        raise Exception("Failed to call Ollama")