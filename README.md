# Muli-view TRELLIS.2

## 🛠️ Installation

### Prerequisites
- **System**: The code is currently tested only on **Linux**.
- **Hardware**: An NVIDIA GPU with at least 24GB of memory is necessary. The code has been verified on NVIDIA A100 and H100 GPUs.
- **Software**:
  - The [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) is needed to compile certain packages. Recommended version is 12.4.
  - [Conda](https://docs.anaconda.com/miniconda/install/#quick-command-line-install) is recommended for managing dependencies.
  - Python version 3.8 or higher is required.

### Installation Steps
1. Clone the repo:
    ```sh
    git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive
    cd TRELLIS.2
    ```

2. Install the dependencies:

    **Before running the following command there are somethings to note:**
    - By adding `--new-env`, a new conda environment named `trellis2` will be created. If you want to use an existing conda environment, please remove this flag.
    - By default the `trellis2` environment will use pytorch 2.6.0 with CUDA 12.4. If you want to use a different version of CUDA, you can remove the `--new-env` flag and manually install the required dependencies. Refer to [PyTorch](https://pytorch.org/get-started/previous-versions/) for the installation command.
    - If you have multiple CUDA Toolkit versions installed, `CUDA_HOME` should be set to the correct version before running the command. For example, if you have CUDA Toolkit 12.4 and 13.0 installed, you can run `export CUDA_HOME=/usr/local/cuda-12.4` before running the command.
    - By default, the code uses the `flash-attn` backend for attention. For GPUs do not support `flash-attn` (e.g., NVIDIA V100), you can install `xformers` manually and set the `ATTN_BACKEND` environment variable to `xformers` before running the code.
    - The installation may take a while due to the large number of dependencies. Please be patient. If you encounter any issues, you can try to install the dependencies one by one, specifying one flag at a time.

    Create a new conda environment named `trellis2` and install the dependencies:
    ```sh
    . ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm
    ```
    The detailed usage of `setup.sh` can be found by running `. ./setup.sh --help`.
    ```sh
    Usage: setup.sh [OPTIONS]
    Options:
        -h, --help              Display this help message
        --new-env               Create a new conda environment
        --basic                 Install basic dependencies
        --flash-attn            Install flash-attention
        --cumesh                Install cumesh
        --o-voxel               Install o-voxel
        --flexgemm              Install flexgemm
        --nvdiffrast            Install nvdiffrast
        --nvdiffrec             Install nvdiffrec
    ```


## 📦 Pretrained Weights

The pretrained model **TRELLIS.2-4B** is available on Hugging Face. Please refer to the model card there for more details.

| Model | Parameters | Resolution | Link |
| :--- | :--- | :--- | :--- |
| **TRELLIS.2-4B** | 4 Billion | 512³ - 1536³ | [Hugging Face](https://huggingface.co/microsoft/TRELLIS.2-4B) |


## 🚀 Usage

### 1. Single-Image to 3D Generation

#### Minimal Example

```python
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
import cv2
import imageio
from PIL import Image
import torch
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils import render_utils
from trellis2.renderers import EnvMap
import o_voxel

# 1. Setup Environment Map
envmap = EnvMap(torch.tensor(
    cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
    dtype=torch.float32, device='cuda'
))

# 2. Load Pipeline
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
pipeline.cuda()

# 3. Load Image & Run
image = Image.open("assets/example_image/T.png")
mesh = pipeline.run(image)[0]
mesh.simplify(16777216) # nvdiffrast limit

# 4. Render Video
video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
imageio.mimsave("sample.mp4", video, fps=15)

# 5. Export to GLB
glb = o_voxel.postprocess.to_glb(
    vertices            =   mesh.vertices,
    faces               =   mesh.faces,
    attr_volume         =   mesh.attrs,
    coords              =   mesh.coords,
    attr_layout         =   mesh.layout,
    voxel_size          =   mesh.voxel_size,
    aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target   =   1000000,
    texture_size        =   4096,
    remesh              =   True,
    remesh_band         =   1,
    remesh_project      =   0,
    verbose             =   True
)
glb.export("sample.glb", extension_webp=True)
```

**Note:** The `.glb` file is exported in `OPAQUE` mode by default. To enable transparency, import the asset into your 3D software and manually connect the texture's alpha channel to the material's opacity or alpha input.

#### Web Demo

```sh
python app.py
```


### 2. Multi-Image to 3D Generation

When multiple images of the same object are available (e.g., front, side, and back views), the `run_multi_image` API fuses all views into a single coherent 3D asset.

#### Python API

```python
from PIL import Image
from trellis2.pipelines import Trellis2ImageTo3DPipeline

pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
pipeline.cuda()

images = [
    Image.open("view_front.png"),
    Image.open("view_side.png"),
    Image.open("view_back.png"),
]

mesh = pipeline.run_multi_image(
    images,
    strategy="adaptive_guidance_weight",          # fusion strategy (see below)
    seed=42,
    sparse_structure_sampler_params={"steps": 12, "guidance_strength": 7.5},
    shape_slat_sampler_params={"steps": 25, "guidance_strength": 3.0},
    tex_slat_sampler_params={"steps": 25, "guidance_strength": 3.0},
)[0]
```

If only one image is provided, `run_multi_image` automatically falls back to the standard single-image `run()` pipeline.

#### Fusion Strategies

<details>
<summary>Six strategies are available via the <code>strategy</code> parameter (Empirically, the `adaptive_guidance_weight` is the best choice) (click to expand)</summary>

| Strategy | Passes / Step | Description |
| :--- | :---: | :--- |
| **`sequential`** | 2 | At denoising step *i*, uses `images[i % N]` as the sole condition — the cheapest option. Each step sees only one view, so multi-view coherence relies on the cyclic ordering of images across steps. |
| **`average`** | 2N | Runs full CFG independently for every image (1 uncond + 1 cond call **per view**), then averages the `pred_x_prev` tensors. Because CFG and its rescale are applied separately per image, a slight bias is introduced when `guidance_rescale > 0`. |
| **`average_right`** | N+1 | Correct Product-of-Experts (PoE) multi-image CFG. One shared uncond call + N cond calls; conditional velocities are **equally averaged**, then CFG (including rescale) is applied **once** on the blended result — eliminating the per-image rescale bias of `average` while halving the forward-pass cost. |
| **`weighted_average`** | N+1 | Same architecture as `average_right` (1 uncond + N cond, CFG once). At each denoising step, **per latent token**, the weight of view *i* is `softmax(−‖v_cond_i − mean_v‖)` where `mean_v` is the cross-view mean velocity. Views whose velocity deviates the least from the consensus receive higher weight, locally suppressing occluded or specular views without penalising them globally. |
| **`adaptive_guidance_weight`** | N+1 | Same architecture as `average_right`. Per-token weight = **guidance magnitude** `‖v_cond_i − v_uncond‖` — a direct proxy for how strongly the model "sees" the corresponding surface region under view *i* (occluded/specular regions produce small guidance signals and are naturally down-weighted). A t-adaptive temperature is used: early steps (t≈1) → near-uniform weights for stable global structure; late steps (t≈0) → sharpened weights so the most confident views drive fine-detail refinement. |
| **`fixed_guidance_rescale`** | N+1 | Theoretically correct PoE with **per-view independent rescale**. `average_right` computes the rescale reference from the *averaged* velocity, which under-estimates variance when views disagree. This strategy instead applies CFG at strength `gs/N` and rescale *independently* for each view (using each view's own `std(x0_cond_i)` as the reference), then combines via PoE: `v_final = Σᵢ v_i_rescaled − (N−1)·v_uncond`. Degrades exactly to `average_right` when `guidance_rescale=0` or all views agree. |

</details>


#### Multi-Image Web Demo

```sh
python app_mv.py
```

Upload 1–4 images of the same object and choose a fusion strategy from the radio buttons before clicking **Generate**.
