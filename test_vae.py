from f5_tts.model.autoencoder_kl import build_generator, extract_vae_features
from pathlib import Path
import librosa
import torch
import torchaudio

model = build_generator(
    path="/inspire/hdd/project/multilingualspeechrecognition/niuzhikang-240108120093/Semantic-VAE/ckpts/semantic_vae_1000k/"
)
print(model)
semantic_path = "/inspire/hdd/project/multilingualspeechrecognition/niuzhikang-240108120093/Semantic-VAE/"
audio_path = Path(f"{semantic_path}/examples/8461_281231_000023_000000.wav")
wav, sr = librosa.load(
    audio_path,
    sr=None,
)

# resample
if sr != model.sample_rate:
    wav = librosa.resample(y=wav, orig_sr=sr, target_sr=model.sample_rate)
    wav = torch.from_numpy(wav).unsqueeze(0)
    wav = model.preprocess(wav, model.sample_rate)  # 1, T

# encode
z_hat, _, _, _ = model.encode(wav.unsqueeze(0))  # 1, T -> 1, 1, T

# decode
x_hat = model.decode(z_hat)

out_path = f"./{Path(audio_path).stem}_recon.wav"
torchaudio.save(out_path, x_hat.squeeze(0).cpu(), sample_rate=model.sample_rate)

