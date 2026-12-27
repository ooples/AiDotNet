# Reference data generators

The C# tests under `tests/AiDotNet.Tests` compare AiDotNet's implementations against fixed values from the
original implementations: the official codec code, librosa, PyWorld, NATSpeech, Hugging Face T5, pyannote.audio,
espeak-ng and Pheme's own modules. This folder holds the scripts
that produce those values, so you can check them yourself or regenerate them.

| Script | Fixture it produces | Reference implementation |
|---|---|---|
| `dac_reference.py` | `Audio/Codecs/ReferenceData/dac_official_layout_reference.json` | Hugging Face `transformers` `DacModel` |
| `encodec_reference.py` | `Audio/Codecs/ReferenceData/encodec_official_layout_reference.json` | Hugging Face `transformers` `EncodecModel` |
| `speechtokenizer_reference.py` | `Audio/Codecs/ReferenceData/speechtokenizer_official_layout_reference.json` | the authors' `speechtokenizer` package |
| `smartedit_reference.py` | `ComputerVision/ReferenceData/smartedit_reference.json` | the official TencentARC/SmartEdit QFormer and interaction module (`--repo`), with Hugging Face CLIP and LLaMA. To reproduce the committed weights use a separate environment with torch 2.16.0+cpu and transformers 5.27.1 in place of the shared pins. |
| `pitch_reference.py` | `Audio/Pitch/ReferenceData/pyworld_dio_stonemask.json` and `natspeech_pitch_cwt.json` | PyWorld, and NATSpeech's `cwt.py` (vendored unchanged in `natspeech_cwt.py`) |
| `tacotron_mel_reference.py` | `TextToSpeech/ReferenceData/librosa_tacotron_mel.json` | librosa |
| `t5_reference.py` | `TextToSpeech/ReferenceData/t5_reference.json` | Hugging Face `transformers` `T5ForConditionalGeneration` (Pheme's text-to-semantic model) |
| `speartts_reference.py` | `TextToSpeech/ReferenceData/speartts_reference.json` | Hugging Face `transformers` `T5ForConditionalGeneration` with its own encoder table (SPEAR-TTS's reading model): label smoothing, a reading-stage SGD step, beam search |
| `chattts_reference.py` | `TextToSpeech/ReferenceData/chattts_reference.json` | 2noise/ChatTTS's `Embed`, `Speaker.apply` and `DVAE` (pass a checkout with `--chattts`) around Hugging Face `LlamaModel` |
| `hift_reference.py` | `TextToSpeech/ReferenceData/hift_reference.json` | FunAudioLLM/CosyVoice's `HiFTGenerator` and `ConvRNNF0Predictor` (pass a checkout with `--cosyvoice`) |
| `wenet_encoder_reference.py` | `TextToSpeech/ReferenceData/wenet_encoder_reference.json` | FunAudioLLM/CosyVoice's wenet `ConformerEncoder` / `TransformerEncoder` with ESPnet relative positions (pass a checkout with `--cosyvoice`) |
| `cosyvoice_decoder_reference.py` | `TextToSpeech/ReferenceData/cosyvoice_decoder_reference.json` | FunAudioLLM/CosyVoice's `ConditionalDecoder` over Matcha-TTS at CosyVoice's pinned commit (pass checkouts with `--cosyvoice` and `--matcha`) |
| `cosyvoice_flow_reference.py` | `TextToSpeech/ReferenceData/cosyvoice_flow_reference.json` | FunAudioLLM/CosyVoice's `MaskedDiffWithXvec`, `InterpolateRegulator` and `ConditionalCFM` (pass checkouts with `--cosyvoice` and `--matcha`) |
| `cosyvoice_lm_reference.py` | `TextToSpeech/ReferenceData/cosyvoice_lm_reference.json` | FunAudioLLM/CosyVoice's `TransformerLM` (pass checkouts with `--cosyvoice` and `--matcha`) |
| `s3tokenizer_v2_reference.py` | `TextToSpeech/ReferenceData/s3tokenizer_v2_reference.json` | xingchensong/S3Tokenizer v2 at 9bf5d84, CosyVoice 2's `speech_tokenizer_v2_25hz` (pass a checkout with `--s3tokenizer`) |
| `qwen2_tokenizer_reference.py` | `TextToSpeech/ReferenceData/qwen2_tokenizer_reference.json` | transformers 5.18's tokenizer over Qwen/Qwen2.5-0.5B's files with CosyVoice 2's added tokens (pass the tokenizer directory with `--qwen`) |
| `s3tokenizer_reference.py` | `TextToSpeech/ReferenceData/s3tokenizer_reference.json` | xingchensong/S3Tokenizer v1 at 9bf5d84, the PyTorch form of CosyVoice's `speech_tokenizer_v1` (pass a checkout with `--s3tokenizer`) |
| `cosyvoice2_flow_reference.py` | `TextToSpeech/ReferenceData/cosyvoice2_flow_reference.json` | FunAudioLLM/CosyVoice's `CausalMaskedDiffWithXvec` (UpsampleConformerEncoder, CausalConditionalCFM/Decoder), offline and streaming (pass `--cosyvoice` and `--matcha`) |
| `hift24_reference.py` | `TextToSpeech/ReferenceData/hift24_reference.json` | FunAudioLLM/CosyVoice's `HiFTGenerator` at 24 kHz (three stages) and its `SineGen2`, CosyVoice 2's vocoder (pass `--cosyvoice`) |
| `../../scripts/reference-fixtures/saved-vocoders-0.236.1/Program.cs` | `TextToSpeech/ReferenceData/vocoders_saved_by_0.236.1.json` | AiDotNet 0.236.1 itself: small vocoders saved by that release, with the waveforms it made (run it in a console project that references that package) |
| `cosyvoice2_lm_reference.py` | `TextToSpeech/ReferenceData/cosyvoice2_lm_reference.json` | FunAudioLLM/CosyVoice's `Qwen2LM` over transformers 5.18's `Qwen2ForCausalLM` (pass `--cosyvoice` and `--matcha`) |
| `cosyvoice_frontend_reference.py` | `TextToSpeech/ReferenceData/cosyvoice_frontend_reference.json` | FunAudioLLM/CosyVoice's `text_normalize` without an external normalizer, with inflect 7.3.1 (pass a checkout with `--cosyvoice`) |
| `world_harvest_reference.py` | `TextToSpeech/ReferenceData/world_harvest_reference.json` | pyworld 0.3.5's `harvest` and `stonemask` (WORLD's C++), and CosyVoice's `compute_f0` built on them |
| `whisper_tiktoken_reference.py` | `TextToSpeech/ReferenceData/whisper_tiktoken_reference.json` | openai-whisper 20250625's multilingual tiktoken encoding at 99 and 100 languages, CosyVoice's text tokenizer |
| `campplus_reference.py` | `TextToSpeech/ReferenceData/campplus_reference.json` | modelscope/3D-Speaker's `CAMPPlus` at 065629c, CosyVoice's x-vector extractor, and CosyVoice's front end for it (torchaudio's `kaldi.fbank`, mean-normalized) (pass a directory holding the `speakerlab` package with `--speakerlab`) |
| `conformer_reference.py` | `TextToSpeech/ReferenceData/soundstorm_conformer_reference.json` | Pheme's `modules/conformer.py` (needs `--pheme`, a checkout of PolyAI-LDN/pheme) |
| `pheme_s2a_reference.py` | `TextToSpeech/ReferenceData/pheme_s2a_reference.json` | Pheme's `modules/s2a_model.py` `TTSConformer` (needs `--pheme`) |
| `valle_reference.py` | `TextToSpeech/ReferenceData/valle_reference.json` | lifeiteng/vall-e's `VALLE` (needs `--valle`, a checkout of lifeiteng/vall-e) |
| `mandarin_g2p_reference.py` | `TextToSpeech/ReferenceData/mandarin_g2p_reference.json` | Plachtaa/VALL-E-X's `chinese_to_ipa` and cn2an (needs `--vallex`, a checkout of Plachtaa/VALL-E-X) |
| `mandarin_g2p_resources.py` | `src/TextToSpeech/FrontEnd/Resources/jieba_*` and `pypinyin_*` (the Mandarin G2P's data, not a test fixture) | jieba 0.42.1 and pypinyin 0.55.0 |
| `vocos_encodec_reference.py` | `TextToSpeech/ReferenceData/vocos_encodec_reference.json` | the vocos package's `VocosBackbone` and `ISTFTHead` (VALL-E 2's decoder) |
| `t5_tokenizer_reference.py` | `Tokenization/ReferenceData/t5_tokenizer_reference.json` | sentencepiece with google-t5/t5-base's `spiece.model` (MusicGen's T5 tokenizer) |
| `deepfactor_reference.py` | `UnitTests/Finance/ReferenceData/deepfactor_reference.json` | the DF-RNN network and training step of GluonTS 0.11 (MXNet), written out in PyTorch |
| `dadapt_adam_reference.py` | `UnitTests/Optimizers/ReferenceData/dadapt_adam_reference.json` | audiocraft's `DAdaptAdam` (needs `--audiocraft`, a checkout of facebookresearch/audiocraft) |
| `meter_reference.py` | `UnitTests/VisionLanguage/ReferenceData/meter_reference.json` | the authors' METER modules at f4f0934 (`clip_model.py`, `bert_model.py`, `heads.py`; needs `--meter`, a checkout of zdou0830/METER) |
| `musicgen_reference.py` | `Audio/ReferenceData/musicgen_reference.json` | audiocraft's `LMModel` with the delay pattern, and a tiny Hugging Face T5 encoder (needs `--audiocraft`) |
| `xvector_reference.py` | `TextToSpeech/ReferenceData/pyannote_xvector_reference.json` | pyannote.audio `XVectorSincNet` |
| `espeak_g2p_reference.py` | `TextToSpeech/ReferenceData/espeak_arctic_phonemes.json` | espeak-ng through `phonemizer` (the front end Pheme was trained with) |
| `g2p_resources.py` | `src/TextToSpeech/FrontEnd/Resources/cmudict.tsv.gz` and `nrl_rules.tsv` (the English G2P's data, not a test fixture) | CMUdict and NRL Report 7948's rules, from pinned sources |
| `classic_tts_text_resources.py` | `src/TextToSpeech/FrontEnd/Resources/f5tts_pinyin_vocabulary.txt.gz` and `cmudict_tacotron_changes.tsv.gz` (data of the classic models' text front ends, not a test fixture) | F5-TTS's vocabulary and the CMUdict 0.7 that Glow-TTS ships |
| `classic_tts_text_reference.py` | `classic_tts_text_reference.json` | the official text code of Tacotron, Deep Voice 3, Transformer TTS, Tacotron 2, Glow-TTS, Grad-TTS, CoMoSpeech, SpeedySpeech, VITS, VITS 2, Matcha-TTS, ForwardTacotron and F5-TTS |
| `parler_tts_reference.py` | `TextToSpeech/ReferenceData/parler_tts_reference.json` | huggingface/parler-tts's `ParlerTTSForConditionalGeneration` (needs `--parler`, a checkout of huggingface/parler-tts, and its own environment; see below) |
| `prompttts_style_reference.py` | `TextToSpeech/ReferenceData/prompttts_style_reference.json` | THUDM/P-tuning-v2's `BertPrefixForSequenceClassification` (PromptTTS's style encoder; needs `--ptuning`, a checkout of THUDM/P-tuning-v2, and the Parler-TTS environment) |
| `styletts_reference.py` | `TextToSpeech/ReferenceData/styletts_reference.json` | yl4579/StyleTTS's `models.py`, `Utils/ASR` and `Utils/JDC`, and resemble-ai/monotonic_align (needs `--styletts`, a checkout of yl4579/StyleTTS, and the Parler-TTS environment with torchaudio, munch, pyyaml and monotonic_align built from its repository) |

## Set up

You need a 64-bit Python 3.12 or newer (librosa 1.0 requires it, and PyTorch has no 32-bit builds).

```
python -m venv .venv
.venv\Scripts\python -m pip install -r tools/reference-data/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install --no-deps pycwt==0.4.0b0
```

pycwt gets its own step because it declares `numpy<2`, while librosa 1.0 needs numpy 2.1 or newer, so pip refuses to
install the two together. pycwt runs correctly on numpy 2 (the checks below pass with it), and `requirements.txt`
already lists what it needs.

On macOS or Linux the interpreter is `.venv/bin/python`.

`diffusers_diffusion_reference.py` runs in a separate environment pinned to diffusers 0.35.0, the release its
scheduler and guidance references come from (`diffusers.guiders` first appears there):

```
python -m venv .venv-diffusers
.venv-diffusers\Scripts\python -m pip install -r tools/reference-data/requirements-diffusers.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv-diffusers\Scripts\python tools/reference-data/diffusers_diffusion_reference.py
```

`diffusers_ddim_family_reference.py` (DDPM, DDIM, PNDM and LCM, for `DiffusersDdimFamilyReferenceTests`) runs in
the same environment.

Parler-TTS's code runs only on `transformers` 4.46 (it imports helpers that later versions removed), so
`parler_tts_reference.py` needs an environment of its own:

```
python -m venv .venv-parler
.venv-parler\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-parler\Scripts\python -m pip install transformers==4.46.1 sentencepiece safetensors "numpy<2.6" protobuf
.venv-parler\Scripts\python tools/reference-data/parler_tts_reference.py --parler <checkout> --stubs <dir>
```

The `parler_tts` package imports descript's `dac` package for its own DAC wrapper, which the script does not use.
Without that package installed, pass `--stubs`, a directory holding `dac/__init__.py` (empty) and `dac/model.py`
(`class DAC: pass`).

## Check the committed fixtures

Run a script with no arguments, from anywhere:

```
.venv\Scripts\python tools/reference-data/dac_reference.py
```

It recomputes every value in its fixture and prints either `matches the reference implementation` or `MISMATCH`
with the values that differ. A mismatch exits with code 1.

- **The codec fixtures must match exactly.** Each one stores its own small random model (the weights, base64-encoded)
  and its input audio. The script loads both into the official implementation and recomputes the latent, the codes
  and the decoded audio.
- **The pitch and spectrogram fixtures are checked to 1e-12, relative.** Their input is the synthetic voice in
  `test_signal.py`, which matches the C# tests' `Signal` helper value for value. PyWorld and the FFT behind librosa
  and pycwt are compiled code, and different builds disagree in the last few digits. That is far tighter than
  the C# tests themselves, which allow 1e-9 to 1e-6.

## Segmentation references

The segmentation generators (`medical_unet_reference.py`, `swinunetr_reference.py`, `transunet_reference.py`,
`universeg_reference.py`, `vimunet_reference.py`, `yolo_seg_reference.py`, `detection_shared_reference.py`, `faster_rcnn_reference.py`, `mask_rcnn_reference.py`, `rcnn_checkpoint_reference.py`, `rcnn_preset_reference.py`, `detr_reference.py`, `medsegdiffv2_reference.py`) run in their own environment, built with
the PyTorch release their fixtures record (`"torch": "2.15.0+cpu"`) rather than the shared `requirements.txt` pin.
The pinned packages go in with one pip command, so pip installs their dependencies (torch's `typing_extensions`,
`sympy`, `filelock` and so on) but cannot move any of them off its pin:

```
python -m venv .venv-seg
.venv-seg\Scripts\python -m pip install torch==2.15.0+cpu numpy==2.5.5 scipy==1.18.1 einops==0.8.2 timm==1.0.32 pydantic==2.14.4 monai==1.5.1 ultralytics==8.4.244 dynamic_network_architectures==0.4.4 --extra-index-url https://download.pytorch.org/whl/cpu
.venv-seg\Scripts\python -m pip install --no-deps git+https://github.com/MIC-DKFZ/MedNeXt.git@0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba
```

`medical_unet_reference.py` also reads three source trees, named by environment variables:

| Variable | Contents |
|---|---|
| `NNUNETV2_SRC` | the extracted nnunetv2 2.9.0 sdist (`pip download nnunetv2==2.9.0 --no-deps --no-binary :all:`) |
| `MAMBA_SSM_SRC` | the extracted mamba_ssm 2.2.2 sdist (`pip download mamba_ssm==2.2.2 --no-deps --no-binary :all:`); only its Python sources are imported |
| `UMAMBA_NETS` | `umamba/nnunetv2/nets` of bowang-lab/U-Mamba at commit `28459e33ca03769800dd35e23c6e62491d1925b5` |

```
set NNUNETV2_SRC=C:\src\nnunetv2-2.9.0
set MAMBA_SSM_SRC=C:\src\mamba_ssm-2.2.2
set UMAMBA_NETS=C:\src\U-Mamba\umamba\nnunetv2\nets
.venv-seg\Scripts\python tools/reference-data/medical_unet_reference.py
```

The other generators download the upstream files they need at the commits pinned in each script (Beckschen/TransUNet,
JJGO/UniverSeg, constantinpape/torch-em, hustvl/Vim and, for `medsegdiffv2_reference.py`, KidsWithTokens/MedSegDiff). Every generator writes its fixture atomically (a temporary
file, then a rename), so an interrupted run leaves the committed fixture intact.

### Stage 5 and 6 segmentation references (#3064)

These run in the same environment (torch 2.15.0+cpu, numpy, timm 1.0.32, einops, torchvision) and share the weight
and input formulas in `_segmentation_reference.py` with the C# helper `SegmentationReferenceData`. Each downloads the
upstream files it needs at a pinned commit and replaces the heavy frameworks (detectron2, fvcore, mmcv, mmengine,
triton) with small pure-PyTorch shims inside the script; the text towers are not run, both sides use a fixed
class-embedding table.

| Script | Fixture | Reference implementation |
|---|---|---|
| `pidnet_vmamba_reference.py` | `ComputerVision/ReferenceData/pidnet_vmamba_reference.json` | XuJiacong/PIDNet@4c158cf2 `models/pidnet.py`; MzeroMiko/VMamba@2ed52ead `Backbone_VSSM` with its pure-PyTorch cross and selective scans; mmsegmentation@b040e147 `UPerHead` / `FCNHead` on a re-implemented `BaseDecodeHead` and `ConvModule` |
| `open_vocab_reference.py` | `ComputerVision/ReferenceData/open_vocab_reference.json` | MendelXu/SAN@e19262d1, KU-CVLAB/CAT-Seg@6d3a188a, xb534/SED@db20d93c, hustvl/MaskAdapter@c0516d8a, open_clip v2.16.0@37b729bc |
| `seem_reference.py` | `ComputerVision/ReferenceData/seem_reference.json` | UX-Decoder/Segment-Everything-Everywhere-All-At-Once@7b2e76db (`seem_v1`), microsoft/BiomedParse@db5c1078 (`seem_demo`); spatial queries use the same evenly spaced picks as AiDotNet instead of random ones |
| `davit_reference.py` | `ComputerVision/ReferenceData/davit_reference.json` | microsoft/X-Decoder@165f8a63 (v2.0) `davit.py` with `davitd3_unicl_lang.yaml`; detectron2 shimmed |
| `ovsam_reference.py` | `ComputerVision/ReferenceData/ovsam_reference.json` | HarborYuan/ovsam@b6f33a33, mmdetection v3.3.0@44ebd17b; mmcv's RoIAlign via `torchvision.ops.roi_align` |
| `tts_mel_reference.py` | `TextToSpeech/ReferenceData/tts_mel_reference.json` | Pass `--official DIR`. Put the F5-TTS, Matcha-TTS, BigVGAN and StyleTTS checkouts under `DIR` in `f5-tts`, `matcha`, `bigvgan` and `styletts` respectively. Non-Attentive Tacotron uses librosa. |
| `bark_reference.py` | `TextToSpeech/ReferenceData/bark_reference.json` | suno-ai/bark's `GPT` and `FineGPT` at a small size: the semantic prompt with its text and history embeddings added, and the fine stage's heads (pass a checkout with `--official`) |
| `prodiff_reference.py` | `TextToSpeech/ReferenceData/prodiff_reference.json` | Rongjiehuang/ProDiff's noise schedules, `GaussianDiffusion` of teacher and student (training loss, distillation target, sampling) and mel losses, with its `DiffNet`, around a fixed stand-in for FastSpeech 2's output (pass a checkout with `--official`) |
| `../../scripts/reference-fixtures/saved-speech-models-0.236.1/Program.cs` | `TextToSpeech/ReferenceData/speech_models_saved_by_0.236.1.json` | Run the generator in a console project referencing NuGet AiDotNet 0.236.1. It saves a small ProDiff with its mel spectrogram and a small Bark. The JSON `package` field records the release DLL’s assembly version, 0.204.0.0. |
| `deep_rl_reference.py` | `ReinforcementLearning/ReferenceData/deep_rl_reference.json` | five updates each of DQN, Double DQN, Dueling DQN, Rainbow, DDPG, TD3, SAC, CQL and IQL, written from the papers in PyTorch |
| `trading_agents_reference.py` | `UnitTests/Finance/ReferenceData/trading_agents_reference.json` | updates of FinancialDQNAgent (Mnih et al. 2015), FinancialA2CAgent (Stable-Baselines3's A2C) and MarketMakingAgent (DDPG), restated in PyTorch |
| `risk_models_reference.py` | `UnitTests/Finance/ReferenceData/risk_models_reference.json` | NeuralVaR's network and value-at-risk loss after the code of Barrera et al. (2026); the arithmetic of NeuralCVaR and NeuralStressTest, restated in PyTorch |

```
python -I tools/reference-data/pidnet_vmamba_reference.py          # verify; add --write to regenerate
```

### Deep reinforcement learning

Run the following command in a Python environment with PyTorch installed. It regenerates all ten cases in memory
and checks the committed fixture without changing it. It exits with status 1 if verification fails. The comparison
checks all keys, lengths and value types and allows an absolute difference of at most `1e-12` for float64 values.

```
python tools/reference-data/deep_rl_reference.py
```

To replace the fixture, add `--write` and then run `DeepRlReferenceTests`.

## Regenerate a fixture

Add `--write`:

```
.venv\Scripts\python tools/reference-data/pitch_reference.py --write
```

For the codec fixtures this keeps the stored weights and input audio and rewrites only the outputs, so the C# tests
keep testing the same model. Run the matching C# tests afterwards, and look at `git diff` before committing.

## DiTTo diffusion reference

The DiTTo diffusion reference is a standalone generator and writes its fixture directly:

```
python tools/reference-data/ditto_diffusion_reference.py path/to/DiT/models.py
```

Use the original `facebookresearch/DiT` revision `ed81ce2229091fd4ecc9a223645f95cf379d582b` for `models.py`. With PyTorch 2.6.0, this generates the complete conditioned/unconditioned field, all 63 parameter gradients, and six complete neural DDIM sampling trajectories. The fixture records the author timestep file hash and separates original float32 timestep features from the labeled double-operator comparison. This is an independent DiTTo equation reference; see [the sampling review](../../docs/text-to-speech/ditto-sampling-review.md) for the numerical policies and limits.

## CosyVoice 3 DiffRO reference

```
python tools/reference-data/cosyvoice_diffro_reference.py
```

With PyTorch 2.6.0 and transformers 5.2.0, this standalone generator writes `cosyvoice_diffro_reference.json`. Original Qwen and T5 forwards supply the complete policy/reward outputs, all 43 learned-tensor gradients, frozen-reference checks, and an actual reward-pretraining SGD step. Package versions and source-file hashes are recorded. The T5 token-to-text reward is an explicit native realization; original CosyVoice reward architecture, weights and fitted hyperparameters are not claimed. See [the DiffRO review](../../docs/text-to-speech/cosyvoice-diffro-review.md).
