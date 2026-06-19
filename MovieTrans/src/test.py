from whisper import ModelDimensions, Whisper
from whisper.audio import log_mel_spectrogram, pad_or_trim
from whisper.decoding import decode, DecodingOptions
from whisper.tokenizer import get_tokenizer
import os
import io
import torch
import numpy as np
import pyaudio

class AudioStream:
    SAMPLE_RATE = 16000
    CHANNELS = 1
    FORMAT = pyaudio.paInt16
    CHUNK = 1024

    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.SAMPLE_RATE,
            input=True,
            frames_per_buffer=self.CHUNK
        )

    def record(self, seconds: float):
        frames = int(seconds * self.SAMPLE_RATE)
        data = self.stream.read(frames, exception_on_overflow=False)
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        return audio

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()



def loadModel(file: str) -> Whisper:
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

def predict(model: Whisper, audio:np.ndarray, prompt_tokens=None): 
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
    
m = loadModel(os.path.join(os.curdir, "assets\\small.pt"))
m.eval()
a = AudioStream()
RECORD_SEC = 0.5          # short, low-latency chunk
ENERGY_GATE = 0.005       # skip near-silence
MAX_PROMPT_TOKENS = 200   # keep context small
history_text = ""         # running transcript

_tokenizer = get_tokenizer(multilingual=False, language="en", task="transcribe")

try:
    print("Listening... Ctrl+C to stop")
    while True:
        audio = a.record(5) 
        if not _is_speech(audio, ENERGY_GATE):
            print("skip")
            continue
        recent = (" " + history_text[-800:]) if history_text else ""
        prompt_tokens = _tokenizer.encode(recent)[-MAX_PROMPT_TOKENS:] if recent else None
        result = predict(m, audio, prompt_tokens)
        text = (result.text or "").strip()
        if not text:
            continue
        print(text, end=" ", flush=True)
        if history_text and not history_text.endswith((" ", "\n")):
            history_text += " "
        history_text += text
except KeyboardInterrupt:
    pass
finally:
    a.close()