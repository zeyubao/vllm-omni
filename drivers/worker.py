"""Real F0 direct-pipeline NPU replay with single-rank backend selection."""
import os, sys, time, json, hashlib, platform, contextlib
from pathlib import Path
import torch
import torch_npu
assert torch.npu.device_count() == 1
torch.npu.set_device(0)
torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
import numpy as np
from PIL import Image
from safetensors import safe_open
from types import SimpleNamespace, ModuleType
api = ModuleType("vllm_omni.entrypoints.openai")
api.__path__ = ["/pr1/vllm_omni/entrypoints/openai"]
sys.modules[api.__name__] = api
from vllm_omni.diffusion.distributed import parallel_state
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3 as pc, transformer_cosmos3 as tc, transformer_cosmos3_edge as te
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.platforms import current_omni_platform
from tests.diffusion.models.cosmos3.test_cosmos3_pipeline import make_request_batch, make_sampling_params

base = Path("/out")
root = Path("/model")
out = base / os.environ["RUN"]
out.mkdir(exist_ok=True)
def dump(name, value):
    (out/name).write_text(json.dumps(value, allow_nan=False, indent=2))

for module in (linear, parameter, tc, te):
    module.get_tensor_model_parallel_rank = lambda: 0
    module.get_tensor_model_parallel_world_size = lambda: 1
tc._get_ulysses_state = lambda: (1, 0, None)
pc.get_local_device = lambda: torch.device("npu:0")
current_omni_platform.resolve_diffusion_attn_backend = lambda **kwargs: DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

torch.manual_seed(0)
torch.distributed.init_process_group("gloo", init_method="file:///tmp/valid-world", rank=0, world_size=1)
parallel_state._WORLD = SimpleNamespace(device_group=torch.distributed.group.WORLD, cpu_group=torch.distributed.group.WORLD,
                                        rank=0, local_rank=0, world_size=1)
parallel_state._PP = SimpleNamespace(rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True)
cfg = OmniDiffusionConfig(model=str(root), dtype=torch.float32, tf_model_config=TransformerConfig.from_dict(
    json.loads((root/"transformer/config.json").read_text())))
print("constructing", os.environ["REVISION"], torch.__version__, torch.get_num_threads())
model = pc.Cosmos3OmniDiffusersPipeline(od_config=cfg).eval()
def weights():
    for file in sorted((root/"transformer").glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as data:
            for key in data.keys():
                yield "transformer." + key, data.get_tensor(key)

with torch.no_grad():
    loaded = model.load_weights(weights())
model.to("npu:0")
print("loaded", len(loaded), type(model.transformer))
from multiprocessing.connection import Listener
import multiprocessing
multiprocessing.current_process().authkey=Path("/tmp/c3-secret").read_bytes()
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
import traceback
cfg.model_config = dict(cfg.model_config or {}, guardrails=False)
cfg.model_class_name = "Cosmos3OmniPipeline"
pre = pc.get_cosmos3_pre_process_func(cfg)
post = pc.get_cosmos3_post_process_func(cfg)
@torch.inference_mode()
def evaluate(prompt, request_id, sp):
    req = pre(OmniDiffusionRequest(prompt=prompt, sampling_params=sp, request_id=request_id))
    result = model.forward(DiffusionRequestBatch(requests=[req]))
    data = post(result.output, sampling_params=sp)
    assert data["metadata"]["common"]["action_only_output"]
    assert "video" not in result.output["payload"]
    print("action-only",request_id,sp.extra_args.get("policy_profile"),tuple(data["payload"]["actions"].shape),flush=True)
    return {**data["payload"],"metadata":data["metadata"]}
dump("worker.json",dict(revision=os.environ["REVISION"],device=torch.npu.get_device_name(0),torch=torch.__version__,weights=len(loaded),model=type(model.transformer).__name__,dtype=str(model.dtype)))
with Listener("/tmp/cosmos3-worker.sock",family="AF_UNIX",authkey=Path("/tmp/c3-secret").read_bytes()) as listener:
    print("READY", flush=True)
    while True:
        with listener.accept() as conn:
            try:
                obj=conn.recv()
                if obj is None:
                    break
                payload=evaluate(*obj)
                conn.send((True,payload))
            except Exception as e:
                traceback.print_exc()
                conn.send((False,repr(e)))
torch.distributed.destroy_process_group()
