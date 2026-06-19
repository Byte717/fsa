import os
import json
import tempfile
import numpy as np
import soundfile as sf
import librosa

from omegaconf import OmegaConf, DictConfig
from nemo.collections.asr.models import ClusteringDiarizer

class NemoApi(object):
    """
    Offline speaker diarization using NVIDIA NeMo:
      - Neural VAD: MarbleNet (vad_multilingual_marblenet)
      - Embeddings: TitaNet-Large
      - Spectral clustering
    Produces [{"start": float, "end": float, "speaker": "S0"}, ...]
    """

    def __init__(self, modelPath: str) -> None:
        """
        modelPath: folder containing:
          - vad_marblenet.nemo
          - titanet_large.nemo
        """
        self.model_dir = os.path.abspath(modelPath)
        self.vad_path = os.path.join(self.model_dir, "vad_marblenet.nemo")
        self.emb_path = os.path.join(self.model_dir, "titanet_large.nemo")

        if not os.path.isfile(self.vad_path):
            raise FileNotFoundError(f"Missing {self.vad_path}")
        if not os.path.isfile(self.emb_path):
            raise FileNotFoundError(f"Missing {self.emb_path}")
        self.cfg = self._build_default_cfg(self.vad_path, self.emb_path)

    def _build_default_cfg(self, vad_path: str, emb_path: str) -> DictConfig:
        """
        Build a minimal NeMo diarization config in-memory.
        Tunables are kept sane for general audio; adjust as needed.
        """
        # Output dir will be set per-inference to a temp folder
        cfg = {
            "diarizer": {
                "manifest_filepath": "",     # filled per file
                "out_dir": "",              # filled per file
                "oracle_vad": False,
                "oracle_num_speakers": False,

                "vad": {
                    "model_path": vad_path,
                    # Post-processing VAD params
                    "parameters": {
                        "onset": 0.5,
                        "offset": 0.4,
                        "pad_onset": 0.05,
                        "pad_offset": 0.05,
                        "min_duration_on": 0.25,
                        "min_duration_off": 0.2,
                        "window_length_in_sec": 0.15,
                        "shift_length_in_sec": 0.01,
                        "normalize_audio": True,
                    },
                },

                "speaker_embeddings": {
                    "model_path": emb_path,
                    "parameters": {
                        "window_length_in_sec": 1.5,
                        "shift_length_in_sec": 0.75,
                        "multiscale_weights": [1.0],
                    },
                },

                "clustering": {
                    "parameters": {
                        "oracle_num_speakers": False,
                        "max_num_speakers": 8,
                        "min_num_speakers": 1,
                        "sparse_search": True,
                        "max_rp_threshold": 0.25,
                        "affinity_threshold": 0.01,
                        "p_value": 0.01,
                    }
                },

                # RTTM + CSV will be written here
                "save_rttm": True,
                "save_json": False,
                "save_csv": False,
                "out_rttm_dir": "",  # filled per file
            }
        }
        return OmegaConf.create(cfg)

    def _loadModel(self, path):
        """
        NeMo models are already referenced via local .nemo paths in the cfg.
        Provided for API parity; nothing else needed here.
        """
        return

    def inference(self, audioArr: np.ndarray, sample_rate: int = 16000) -> list[dict[str, float | str]]:
        """
        Run diarization on a numpy waveform.
        Will write a temp WAV + manifest under the hood, then parse RTTM.
        """
        if audioArr.ndim > 1:
            audioArr = np.mean(audioArr, axis=1)

        # Keep NeMo happy: 16 kHz mono float32
        if sample_rate != 16000:
            audioArr = librosa.resample(audioArr.astype(np.float32), orig_sr=sample_rate, target_sr=16000)
            sr = 16000
        else:
            sr = sample_rate
            audioArr = audioArr.astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            wav_path = os.path.join(td, "audio.wav")
            sf.write(wav_path, audioArr, sr)

            manifest_path = os.path.join(td, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                # NeMo manifest expects one JSON per line
                # "audio_filepath", "offset" (sec), "duration" (sec), "label"
                dur = len(audioArr) / float(sr)
                line = {"audio_filepath": wav_path, "offset": 0.0, "duration": dur, "label": "infer"}
                f.write(json.dumps(line) + "\n")

            out_dir = os.path.join(td, "out")
            os.makedirs(out_dir, exist_ok=True)

            # Clone the base cfg and set per-run paths
            cfg = OmegaConf.create(OmegaConf.to_container(self.cfg, resolve=True))
            cfg.diarizer.manifest_filepath = manifest_path
            cfg.diarizer.out_dir = out_dir
            cfg.diarizer.out_rttm_dir = out_dir

            # Run NeMo diarizer
            diarizer = ClusteringDiarizer(cfg=cfg)
            diarizer.diarize()

            # Parse RTTM
            rttm_files = [f for f in os.listdir(out_dir) if f.endswith(".rttm")]
            if not rttm_files:
                return []

            rttm_path = os.path.join(out_dir, rttm_files[0])
            return self._parse_rttm(rttm_path)

    def inferenceFile(self, filename: str)-> list[dict[str, float | str]]:
        """
        Run diarization on an audio file path.
        """
        audio, sr = sf.read(filename, always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return self.inference(audio, sample_rate=sr)

    # ---------- helpers ----------

    def _parse_rttm(self, rttm_path: str):
        """
        RTTM format lines look like:
        SPEAKER <file> 1 <start> <dur> <..> <..> <speaker_id> <..>
        We’ll map distinct speaker_ids to S0, S1, ...
        """
        segments = []
        spk_map = {}
        next_id = 0

        with open(rttm_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.strip().split()
                if len(parts) < 9 or parts[0] != "SPEAKER":
                    continue
                start = float(parts[3])
                dur = float(parts[4])
                spk_raw = parts[7]  # original speaker label within file

                if spk_raw not in spk_map:
                    spk_map[spk_raw] = f"S{next_id}"
                    next_id += 1

                segments.append({
                    "start": round(start, 3),
                    "end": round(start + dur, 3),
                    "speaker": spk_map[spk_raw]
                })

        # Merge adjacent segments with same speaker if they abut
        segments.sort(key=lambda x: x["start"])
        merged = []
        for seg in segments:
            if not merged:
                merged.append(seg)
                continue
            last = merged[-1]
            if seg["speaker"] == last["speaker"] and abs(seg["start"] - last["end"]) < 1e-3:
                last["end"] = seg["end"]
            else:
                merged.append(seg)
        return merged
