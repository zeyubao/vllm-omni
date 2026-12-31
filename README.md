# Cosmos3-Edge integration replay for vllm-project/vllm-omni#11092

The candidate is `fab05020c2dc2f192d8e289d58741d3dddca3f01`. The previous PR head is `beae41d166aea1e2a40af61c5273f626c99db126`. Upstream and merge base are `b29dddaef71dc88b7f4a1b00a0cd0294b53735ec`.

## Check without inference

Run `sha256sum -c SHA256SUMS` and `python3 verify.py` from this directory. The verifier compares every recorded action with its synchronous baseline, checks that each stream has 16 ordered rows and an early first event, verifies the matching video files and recomputes the summary. The [first stream](npu/timed-0/r0-stream.json) contains both the full output and its 16 callbacks. Compare it with [synchronous HAS](npu/timed-0/r0-has.json). The [summary](summary.json) includes the previous head and the candidate separately.

The two independent candidate runs used Ascend 910B1 devices 0 and 1. The previous PR ran on a third 910B1. Each ran one warmup followed by six measured action-only calls per mode in rotated order, then one separate video-enabled call per mode. Each request used the same F0 checkpoint, image, JSON prompt, seed 0, batch size one, FP32, ten steps and 16 actions. Videos are 256×256, 17 frames, 20 fps, 0.85 seconds. The MP4s are viewable encodings. The raw NumPy array hashes are in raw-frame-hashes.json. Raw frame files are excluded to keep the archive small.

For the candidate, the first action arrived at a median 130.78 ms with streaming and 571.48 ms with synchronous HAS. The full call took 576.19 ms and 571.48 ms respectively. Each number covers 12 measured calls. Peak allocated memory was 14711.65 MiB. First action means time from direct forward entry to the first loopback callback or synchronous return. Sampler timing starts before action preparation and ends at publisher finish entry or synchronous diffuse return, with device synchronization. Drain measures the remaining wait for delivery acknowledgements. Comparisons across cards have hardware and load variability. This probe covers one fixed input and cannot establish service performance, closed-loop success or general quality.

## Run with weights

Use one visible 910B1 per worker and mount the selected source tree at /pr1, F0 Diffusers directory at /model, and a writable copy of npu/ at /out. Run the following with RUN set to the record group and REVISION to the selected full commit.

```bash
export PYTHONPATH=/pr1:$PYTHONPATH ASCEND_RT_VISIBLE_DEVICES=0 VLLM_OMNI_TARGET_DEVICE=npu
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -u /out/timed.py
```

The replay used Python 3.12.13, PyTorch 2.10.0, torch-npu 2.10.0.post7, diffusers 0.42.0 and a vLLM 0.34 Ascend environment with the `vllm/distributed/pp_transport` package mounted from vLLM `770a0d5eab903ce8c34f7fd24334cb190dabae94` for import compatibility. The driver configures single-rank metadata, selects SDPA, uses a real loopback receiver and bypasses the OpenAI server initializer. It does not exercise pipeline parallel transport. Checkpoint files are excluded. The model path in request.json is redacted, and per-request channel tokens are omitted.

The CPU tests used Python 3.12.13, PyTorch 2.14 CPU and vLLM source `770a0d5eab903ce8c34f7fd24334cb190dabae94`. Run `python3 gloo.py` with the candidate on PYTHONPATH for the separate two-rank rejection probe. Both ranks must reject the channel before inference. JUnit reports omit the local container hostname.
