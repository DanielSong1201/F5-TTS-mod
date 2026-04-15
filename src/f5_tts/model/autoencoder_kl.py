import torch
from f5_tts.dac.model import DAC
from pathlib import Path
import json

def make_pad_mask(lengths, max_len: int = 0) -> torch.Tensor:
    """
    Args:
      lengths:
        A 1-D tensor containing sentence lengths.
      max_len:
        The length of masks.
    Returns:
      Return a 2-D bool tensor, where masked positions
      are filled with `True` and non-masked positions are
      filled with `False`.
    >>> lengths = torch.tensor([1, 3, 2, 5])
    >>> make_pad_mask(lengths)
    tensor([[False,  True,  True,  True,  True],
            [False, False, False,  True,  True],
            [False, False,  True,  True,  True],
            [False, False, False, False, False]])
    >>> lengths = torch.tensor([0, 2, 1, 4])
    >>> make_pad_mask(lengths)
    tensor([[True,  True,  True,  True,  True],
            [False, False, True,  True,  True],
            [False, True,  True,  True,  True],
            [False, False, False, False, True]])
    """
    if type(lengths) is list:
        lengths = torch.tensor(lengths)
    assert lengths.ndim == 1, lengths.ndim
    max_len = max(max_len, lengths.max())
    n = lengths.size(0)
    seq_range = torch.arange(0, max_len, device=lengths.device)
    expaned_lengths = seq_range.unsqueeze(0).expand(n, max_len)
    return expaned_lengths >= lengths.unsqueeze(-1)

@torch.no_grad()
def process_online(signal, generator, **kwargs):
    audio_data = generator.preprocess(signal, generator.sample_rate)
    latent, mu, log_var, kl_loss = generator.encode(audio_data)
    pre_proj_latent = generator.reparameterize(mu, log_var)
    return pre_proj_latent.transpose(1, 2)

def read_json_file(metainfo_path):
    with open(metainfo_path, "r") as f:
        data = json.load(f)
    return data


def load_state(
    save_path: str,
):
    metainfo = read_json_file(Path(save_path) / "metainfo.json")
    ckpt = torch.load(
        Path(save_path) / "dac" / "ema_state_dict.pth", map_location="cpu"
    )

    ckpt = {k.replace("ema_model.", ""): v for k, v in ckpt.items()}
    ckpt = {k: v for k, v in ckpt.items() if not k.startswith("projectors")}
    metainfo["DAC"]["bigvgan_conf"] = "/inspire/hdd/project/multilingualspeechrecognition/niuzhikang-240108120093/Semantic-VAE/conf/bigvgan_conf/bigvgan_v2_16khz_40hz_base_vae64.json"
    model = DAC(**metainfo["DAC"])
    del model.projectors
    model.load_state_dict(ckpt, strict=False)
    model.eval()
    return model

def build_generator(path=None):
    parts = path.rsplit('/', 1)
    path = parts[0]
    model_tag = parts[1]
    generator = load_state(
        save_path=path,
    )
    generator.eval()
    for param in generator.parameters():
        param.requires_grad = False
    return generator

@torch.no_grad()
def extract_vae_features(
    # vae_type,
    generator,
    vae_features,
    vae_padding_mask,
):
    # if vae_type == "dac":
    vae_features = process_online(
        vae_features,
        generator,
    ).transpose(1, 2).detach()
    # print(vae_features.shape)
    original_valid_lengths = vae_padding_mask.sum(dim=1)

    valid_feature_lengths = torch.ceil(original_valid_lengths.float() / generator.hop_length).long()
    vae_padding_mask = ~make_pad_mask(valid_feature_lengths, max_len=valid_feature_lengths.max().item()) # B t
    return vae_features, vae_padding_mask, valid_feature_lengths