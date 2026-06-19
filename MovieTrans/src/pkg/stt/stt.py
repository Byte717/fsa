from whisper import ModelDimensions, Whisper
from whisper.audio import log_mel_spectrogram, pad_or_trim
from whisper.decoding import decode, DecodingOptions
from whisper.tokenizer import get_tokenizer
import os
import io
import torch
import numpy as np
import requests

_MODELS = {
    "tiny.en": "https://openaipublic.azureedge.net/main/whisper/models/d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03/tiny.en.pt",
    "tiny": "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt",
    "base.en": "https://openaipublic.azureedge.net/main/whisper/models/25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead/base.en.pt",
    "base": "https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt",
    "small.en": "https://openaipublic.azureedge.net/main/whisper/models/f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872/small.en.pt",
    "small": "https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt",
    "medium.en": "https://openaipublic.azureedge.net/main/whisper/models/d7440d1dc186f76616474e0ff0b3b6b879abc9d1a4926b7adfa41db2d497ab4f/medium.en.pt",
    "medium": "https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt",
    "large-v1": "https://openaipublic.azureedge.net/main/whisper/models/e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a/large-v1.pt",
    "large-v2": "https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt",
    "large-v3": "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt",
    "large": "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt",
    "large-v3-turbo": "https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt",
    "turbo": "https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt",
}

def loadTranscriberModel(file: str) -> Whisper:
    if not os.path.isfile(file):
        raise Exception("Model not loaded because file is not in the system")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_file = open(file, "rb").read()
    with (io.BytesIO(checkpoint_file)) as fp:
        kwargs = {"weights_only": True}
        checkpoint = torch.load(fp, map_location=device, **kwargs)
    del checkpoint_file
    dims = ModelDimensions(**checkpoint["dims"])
    model = Whisper(dims)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)

def predictSTT(model: Whisper, audio:np.ndarray, prompt_tokens=None): 
    audio_t = torch.from_numpy(audio)
    mel = log_mel_spectrogram(pad_or_trim(audio_t)).unsqueeze(0)
    opts = DecodingOptions( 
        language="en",
        temperature=0.0,
        without_timestamps=True,
        suppress_blank=True,
        prompt=prompt_tokens
    )
    dec = decode(model, mel, opts)
    return dec[0] if isinstance(dec, list) else dec


def rms(x: np.ndarray) -> float:
    """Root-mean-square energy of a mono audio chunk mapped to [-1, 1]."""
    return float(np.sqrt(np.mean(x**2)))

def _is_speech(x: np.ndarray, gate: float) -> bool:
    return rms(x) > gate

def downloadWeights(modelName:str, path:str) -> str:
    url = _MODELS.get(modelName, "")
    if url == "":
        raise Exception("model dont exist man, wtf r u doing")
    # download to path given
    filename = url.split("/")[-1]
    full_path = os.path.join(path, filename)
    if os.path.exists(full_path):
        return full_path
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(full_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    return full_path