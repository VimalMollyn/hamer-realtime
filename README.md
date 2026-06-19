# HaMeR: Hand Mesh Recovery
Code repository for the paper:
**Reconstructing Hands in 3D with Transformers**

[Georgios Pavlakos](https://geopavlakos.github.io/), [Dandan Shan](https://ddshan.github.io/), [Ilija Radosavovic](https://people.eecs.berkeley.edu/~ilija/), [Angjoo Kanazawa](https://people.eecs.berkeley.edu/~kanazawa/), [David Fouhey](https://cs.nyu.edu/~fouhey/), [Jitendra Malik](http://people.eecs.berkeley.edu/~malik/)

[![arXiv](https://img.shields.io/badge/arXiv-2312.05251-00ff00.svg)](https://arxiv.org/pdf/2312.05251.pdf)  [![Website shields.io](https://img.shields.io/website-up-down-green-red/http/shields.io.svg)](https://geopavlakos.github.io/hamer/)     [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rQbQzegFWGVOm1n1d-S6koOWDo7F2ucu?usp=sharing)  [![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/geopavlakos/HaMeR)

![teaser](assets/teaser.jpg)

## ⚡ Realtime webcam demo (Apple Silicon / macOS)

This fork adds `realtime_demo.py`, a realtime hand tracker that runs from your
webcam on a MacBook (Apple Silicon). It reaches **~34 FPS for one hand / ~18 FPS
for two** with the full 3D mesh overlay on an M4 MacBook Air — about **5× faster
than the naive port** — by getting everything off the (fanless, throttling) GPU:

- **Hand detection** → [`fasthands`](https://pypi.org/project/fasthands/), a CoreML/ANE
  port of MediaPipe Hands (~1 ms/frame), instead of detectron2 + ViTPose.
- **HaMeR (ViT-H + MANO head + MANO mesh)** → one CoreML model on the **Apple
  Neural Engine**, run at a lower input resolution (192×144), pure numpy I/O, no
  torch at inference. ~22 ms/hand.
- **Rendering** → a custom **C rasterizer** (`fast_render.c`, ~2 ms) instead of
  pyrender/OpenGL (~30–90 ms), so the GPU stays idle and cool.

**Setup (uv):**
```bash
bash setup_mac_uv.sh          # creates a Python 3.10 venv and installs deps
# then drop MANO_RIGHT.pkl into _DATA/data/mano/  (see step 4 of the script)
pip install fasthands         # CoreML/ANE hand detector (or: uv pip install fasthands)
python convert_to_coreml.py --arch full-lowres   # build the ANE HaMeR model
```

**Run:**
```bash
python realtime_demo.py                       # auto: ANE model + C renderer, ~34 FPS
python realtime_demo.py --render keypoints     # 2D skeleton overlay
python realtime_demo.py --camera-id 0          # pick a different camera
python realtime_demo.py --every-n 2            # update pose every 2nd frame
```
Press `q` or `ESC` to quit. If left/right hands look swapped, add `--swap-hands`.
Grant your terminal camera access under *System Settings → Privacy & Security → Camera*.

### How fast, and why (M4 MacBook Air, one hand, mesh overlay)

| Pipeline | FPS |
|---|---|
| Naive (MediaPipe Tasks + ViT-H on MPS + pyrender) | ~6 |
| + ViT-H on the ANE (CoreML) | ~11 |
| + low-res ANE model + fasthands + C renderer | **~34** |

The **fanless** Air is the key constraint: the GPU throttles ~8× under sustained
load (ViT-H backbone 92 ms cold → 780 ms hot on MPS), while the ANE barely moves.
So the strategy is *put everything on the ANE or the CPU and leave the GPU idle*.

Per-stage cost: fasthands detect ~1 ms · ANE HaMeR ~22 ms · C render ~2 ms.

### CoreML conversion details

`convert_to_coreml.py` converts HaMeR to CoreML (`--arch`):
`full-lowres` (default, whole model at 192×144), `full` (whole model at 256),
`backbone` (just ViT-H), `ane` (Apple's ANE-transformer layout). Add
`--palettize 6` for 6-bit weight palettization (default model is palettized).
The compute plan confirms ~94–100% of ops on the `MLNeuralEngineComputeDevice`,
and outputs match PyTorch to cosine ≥0.999 (low-res 192×144 vs full-res: cosine
0.9993, ~3 mm; +6-bit palette: cosine 0.9996). `benchmark_coreml.py` reports
latency + per-op device.

What helped, in order: low-res input (2.4×), then **6-bit palettization**
(~1.6× isolated, cosine 0.9996; mostly thermal-masked end-to-end but halves the
model and runs cooler). What *didn't*: 4-bit palette (cosine 0.95, too lossy);
int8 quant (~15%); batch-2 (slower than two batch-1 calls — the ANE favors
batch-1); Apple's manual ANE-transformer layout `ane_vit.py` (coremltools 9
already maps the stock transformer fully onto the ANE); and `coreai-torch`
(`convert_coreai_torch.py`) — converts with cosine 1.0 but its beta runtime is
~300× slower than coremltools.

## News

- [2026/02] Check out our [new work](https://gkarv.github.io/hand-texture-module/) using learned texture priors to improve HaMeR.
- [2024/06] HaMeR received the 2nd place award in the Ego-Pose Hands task of the Ego-Exo4D Challenge! Please check the [validation report](https://www.cs.utexas.edu/~pavlakos/hamer/resources/egoexo4d_challenge.pdf).
- [2024/05] We have released the evaluation pipeline!
- [2024/05] We have released the HInt dataset annotations! Please check [here](https://github.com/ddshan/hint).
- [2023/12] Original release!

## Installation
First you need to clone the repo:
```
git clone --recursive https://github.com/geopavlakos/hamer.git
cd hamer
```

We recommend creating a virtual environment for HaMeR. You can use venv:
```bash
python3.10 -m venv .hamer
source .hamer/bin/activate
```

or alternatively conda:
```bash
conda create --name hamer python=3.10
conda activate hamer
```

Then, you can install the rest of the dependencies. This is for CUDA 11.7, but you can adapt accordingly:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117
pip install -e .[all]
pip install -v -e third-party/ViTPose
```

You also need to download the trained models:
```bash
bash fetch_demo_data.sh
```

Besides these files, you also need to download the MANO model. Please visit the [MANO website](https://mano.is.tue.mpg.de) and register to get access to the downloads section.  We only require the right hand model. You need to put `MANO_RIGHT.pkl` under the `_DATA/data/mano` folder.

### Docker Compose

If you wish to use HaMeR with Docker, you can use the following command:

```
docker compose -f ./docker/docker-compose.yml up -d
```

After the image is built successfully, enter the container and run the steps as above:

```
docker compose -f ./docker/docker-compose.yml exec hamer-dev /bin/bash
```

Continue with the installation steps:

```bash
bash fetch_demo_data.sh
```

## Demo
```bash
python demo.py \
    --img_folder example_data --out_folder demo_out \
    --batch_size=48 --side_view --save_mesh --full_frame
```

## HInt Dataset
We have released the annotations for the HInt dataset. Please follow the instructions [here](https://github.com/ddshan/hint)

## Training
First, download the training data to `./hamer_training_data/` by running:
```
bash fetch_training_data.sh
```

Then you can start training using the following command:
```
python train.py exp_name=hamer data=mix_all experiment=hamer_vit_transformer trainer=gpu launcher=local
```
Checkpoints and logs will be saved to `./logs/`.

## Evaluation
Download the [evaluation metadata](https://www.dropbox.com/scl/fi/7ip2vnnu355e2kqbyn1bc/hamer_evaluation_data.tar.gz?rlkey=nb4x10uc8mj2qlfq934t5mdlh) to `./hamer_evaluation_data/`. Additionally, download the FreiHAND, HO-3D, and HInt dataset images and update the corresponding paths in  `hamer/configs/datasets_eval.yaml`.

Run evaluation on multiple datasets as follows, results are stored in `results/eval_regression.csv`. 
```bash
python eval.py --dataset 'FREIHAND-VAL,HO3D-VAL,NEWDAYS-TEST-ALL,NEWDAYS-TEST-VIS,NEWDAYS-TEST-OCC,EPICK-TEST-ALL,EPICK-TEST-VIS,EPICK-TEST-OCC,EGO4D-TEST-ALL,EGO4D-TEST-VIS,EGO4D-TEST-OCC'
```

Results for HInt are stored in `results/eval_regression.csv`. For [FreiHAND](https://github.com/lmb-freiburg/freihand) and [HO-3D](https://codalab.lisn.upsaclay.fr/competitions/4318) you get as output a `.json` file that can be used for evaluation using their corresponding evaluation processes.

## Acknowledgements
Parts of the code are taken or adapted from the following repos:
- [4DHumans](https://github.com/shubham-goel/4D-Humans)
- [SLAHMR](https://github.com/vye16/slahmr)
- [ProHMR](https://github.com/nkolot/ProHMR)
- [SPIN](https://github.com/nkolot/SPIN)
- [SMPLify-X](https://github.com/vchoutas/smplify-x)
- [HMR](https://github.com/akanazawa/hmr)
- [ViTPose](https://github.com/ViTAE-Transformer/ViTPose)
- [Detectron2](https://github.com/facebookresearch/detectron2)

Additionally, we thank [StabilityAI](https://stability.ai/) for a generous compute grant that enabled this work.

## Open-Source Contributions
- [Wentao Hu](https://vincenthu19.github.io/) integrated the hand parameters predicted by HaMeR into SMPL-X - [Mano2Smpl-X](https://github.com/VincentHu19/Mano2Smpl-X)

## Citing
If you find this code useful for your research, please consider citing the following paper:

```bibtex
@inproceedings{pavlakos2024reconstructing,
    title={Reconstructing Hands in 3{D} with Transformers},
    author={Pavlakos, Georgios and Shan, Dandan and Radosavovic, Ilija and Kanazawa, Angjoo and Fouhey, David and Malik, Jitendra},
    booktitle={CVPR},
    year={2024}
}
```
