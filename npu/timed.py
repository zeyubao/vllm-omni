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
out = base / ("timed-" + os.environ["RUN"])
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
test = json.loads((base/"request.json").read_text())
assert hashlib.sha256((base/"input.png").read_bytes()).hexdigest() == test["input_sha256"]
image = model.video_processor.preprocess(Image.open(base/"input.png").convert("RGB"), height=256, width=256)
integrated = Path("/pr1/vllm_omni/entrypoints/cosmos3/action_receiver.py").exists()
if integrated:
    from vllm_omni.entrypoints.cosmos3.action_receiver import receive_actions
dump("environment.json", dict(revision=os.environ["REVISION"], integrated=integrated, device=torch.npu.get_device_name(0),
     machine=platform.machine(), torch=torch.__version__, dtype=str(model.dtype), loaded=len(loaded),
     transformer=type(model.transformer).__name__, threads=torch.get_num_threads(), python=sys.version))

marks = {}
def stamped():
    torch.npu.synchronize()
    return time.monotonic()
prepare, diffuse = model._prepare_action_latents, model.diffuse
def prepare_observed(*args, **kwargs):
    marks["sampling_start"] = stamped()
    return prepare(*args, **kwargs)
def diffuse_observed(*args, **kwargs):
    result = diffuse(*args, **kwargs)
    if "sampling_end" not in marks:
        marks["sampling_end"] = stamped()
    return result
model._prepare_action_latents = prepare_observed
model.diffuse = diffuse_observed
if integrated:
    from vllm_omni.diffusion.models.cosmos3.action_publisher import ActionPublisher
    finish = ActionPublisher.finish
    def finish_observed(self):
        marks["sampling_end"] = stamped()
        finish(self)
        marks["drain_end"] = time.monotonic()
    ActionPublisher.finish = finish_observed

@torch.inference_mode()
def run(mode, video, label):
    options = dict(test["extra_params"], return_video=video)
    if mode == "constant":
        options.update(policy_profile="libero10_native_constant_v1", action_time_schedule="constant_euler")
    marks.clear()
    events, steps = [], []
    def clock():
        return 1000 * (time.monotonic() - start)
    def accept(i, row):
        events.append(dict(index=i, ms=clock(), action=row))
    with receive_actions(0, accept) if mode == "stream" else contextlib.nullcontext() as receiver:
        if receiver:
            os.environ["VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL"] = f"http://127.0.0.1:{receiver.port}"
            options.update(action_stream=receiver.channel)
        params = make_sampling_params(height=256, width=256, num_frames=17, num_inference_steps=10,
            guidance_scale=1.0, guidance_scale_provided=True, frame_rate=20, seed=0, flow_shift=1.0,
            extra_args=options)
        request = make_request_batch({"prompt":test["fields"]["prompt"], "modalities":["video"],
             "additional_information":{"preprocessed_image":image.clone()}}, params)
        hook = model.transformer.register_forward_hook(lambda *args: steps.append(clock()))
        print("begin", mode, time.ctime())
        torch.npu.synchronize()
        start = time.monotonic()
        result = model.forward(request)
        torch.npu.synchronize()
        elapsed = clock()
        hook.remove()
        data = result.output["payload"]
        actions = data["actions"][0].float().cpu().numpy()
        assert actions.shape == (16,10) and np.isfinite(actions).all() and len(steps) == 10
        if receiver:
            receiver.verify({"status":"completed", "action":{"data":actions.tolist()}})
            assert len(events) == 16 and events[0]["ms"] < steps[-1]
        ref = json.loads((base/("reference-constant.json" if mode=="constant" else "reference-has.json")).read_text())
        error = np.abs(actions - np.asarray(ref))
        record = dict(mode=mode, options={k: v for k, v in options.items() if k != "action_stream"}, model_metadata=result.output["metadata"], actions=actions.tolist(),
                      wall_ms=elapsed, transformer_end_ms=steps, events=events, max_abs_vs_older_npu=error.max().item(),
                      mean_abs_vs_older_npu=error.mean().item())
        record["sampler_ms"] = 1000 * (marks["sampling_end"] - marks["sampling_start"])
        record["drain_ms"] = 1000 * (marks["drain_end"] - marks["sampling_end"]) if receiver else None
        record["ttfa_ms"] = events[0]["ms"] if receiver else elapsed
        record["peak_allocated_mib"] = torch.npu.max_memory_allocated()/2**20
        dump(label+".json", record)
        print("completed",mode,elapsed,"max error vs older NPU",error.max(),"events",len(events))
        if video:
            frames = data["video"].float().cpu()
            print("frames",frames.shape,frames.amin().item(),frames.amax().item())
            assert torch.isfinite(frames).all()
            np.save(out/(label+".npy"),frames.numpy())
        return actions

modes = ["constant", "has"] + (["stream"] if integrated else [])
index = int(os.environ["RUN"]) % 2
if index:
    modes.reverse()
for mode in modes:
    run(mode, False, "warmup-"+mode)
for i in range(6):
    for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
        run(mode, False, f"r{i}-{mode}")

for mode in modes:
    run(mode, True, mode+"-video")
print("SUCCESS", os.environ["REVISION"])
torch.distributed.destroy_process_group()
