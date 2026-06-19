import io
import soundfile as sf
import numpy as np
import torch


from assets.openvoice.api import ToneColorConverter
from assets.openvoice import se_extractor
from TTS.api import TTS

from Constants import Constants

class VoiceReplicator:

    def __init__(self, voiceSamples:np.ndarray, targetLanguage:str) -> None:

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.converter = ToneColorConverter(Constants.ReplicationConstants.converterConfigDirectory, device=self.device)
        self.converter.load_ckpt(Constants.ReplicationConstants.converterCheckpt)

        if voiceSamples.ndim == 1:
            tgt_np = voiceSamples.astype(np.float32)
        else:
            tgt_np = voiceSamples.mean(axis=0).astype(np.float32)

        self.target_se = torch.from_numpy(tgt_np).to(self.device)

        self.language = targetLanguage

        self.tts = TTS(Constants.ReplicationConstants.TTSPath, gpu=torch.cuda.is_available())
    


    def speakText(self, text:str) -> np.ndarray:
        audio_bytes = self.tts.tts(text=text, language=self.language, speaker_wav=None)

        if isinstance(audio_bytes, bytes):
            wav, _ = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        else:
            wav = audio_bytes.astype(np.float32)

        buf = io.BytesIO()
        sf.write(buf, wav, 22050, format="wav")
        buf.seek(0)
        source_se, _ = se_extractor.get_se(buf, self.converter, vad=True)
        out_buf = io.BytesIO()
        
        self.converter.convert(
            audio_src_path=buf,        # accepts file-like
            src_se=source_se,
            tgt_se=self.target_se,
            output_path=out_buf,       # file-like output buffer
            message="@MyShell"
        )
        out_buf.seek(0)

        final_wav, _ = sf.read(out_buf, dtype="float32")
        if final_wav.ndim > 1:
            final_wav = final_wav.mean(axis=1)
        return final_wav