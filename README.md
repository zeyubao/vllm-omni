# Cosmos3-Edge review follow-up

| Change | Tested revision | HTTP job records | Direct replay |
| --- | --- | --- | --- |
| [#11506](https://github.com/vllm-project/vllm-omni/pull/11506) | `72466b8347b8ac40026d3106214d04724f0178f0` | [constant](http11506/constant.json), [HAS](http11506/has.json) | [model](model/) |
| [#11092](https://github.com/vllm-project/vllm-omni/pull/11092) | `68337e10d359aa2914e89fb19ca2e41c865c62fb` | [constant](http11092/constant.json), [HAS](http11092/has.json), [stream](http11092/stream.json) | [worker A](stack-a/), [worker B](stack-b/) |

Run `sha256sum -c SHA256SUMS` followed by `python3 verify.py` from the extracted directory. The verifier checks the posted and completed job IDs, the 16×10 action arrays, all 16 streamed rows in order, the recorded direct replays, matching video files, and the saved raw-frame digests. It recomputes [summary.json](summary.json) without inference. The previous model and integration heads were `49fd0a4de` and `fab05020c` respectively. The previous integration comparison uses one of the previously published workers. Checkpoints and uncompressed arrays are excluded.

## HTTP checks

Each revision ran in its own network-isolated container. Uvicorn served the revision’s FastAPI router and OmniOpenAIServingVideo. A local engine adapter forwarded the prompt and sampling parameters over an authenticated Unix socket to a second process running the same checkout’s preprocessing, F0 weights on an Ascend 910B1, pipeline and postprocessing. The adapter returned the real payload and metadata. The stock job code populated action.data. The worker asserted no generated video in the action-only payload. See the [client](drivers/client.py), [API adapter](drivers/server.py) and [worker](drivers/worker.py).

The client posted input.png with the fixed JSON prompt, polled GET /v1/videos/{id}, and verified the returned actions. The integrated client also verified ordered HTTP callbacks against the completed job. The [unmodified recipe](drivers/recipe.py) ran separately on the integration with its own short prompt and [16 callbacks](http11092/recipe-actions.txt). This checks the live HTTP boundary, but the adapter replaces the production engine orchestration. No CLI deployment or HTTP latency conclusion is claimed.

The front end used Python 3.12.13, torch 2.14 CPU and vLLM source `770a0d5eab903ce8c34f7fd24334cb190dabae94`. The NPU process used torch 2.10.0, torch-npu 2.10.0.post7, diffusers 0.42.0, and a vLLM 0.34 Ascend environment with the vLLM 0.36 pp_transport module mounted for import compatibility. Both used the exact PR sources mounted at /pr1. To repeat with equivalent runtimes, mount the F0 Diffusers directory at /model and a writable working copy of the drivers and input files at /out. Keep the Unix socket and its random 32-byte authentication key /tmp/c3-secret private inside the disposable container. Start the worker with REVISION, RUN, OMP_NUM_THREADS=3 and a single visible NPU. Set VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL=http://127.0.0.1:39661 on the integration worker. Start server.py with the CPU runtime. Run client.py with the same RUN directory and arguments `constant has`, adding `stream` for the integration.

## Direct replays

[Driver](drivers/timed.py). Single rank, SDPA, F0, FP32, one fixed input, seed 0, 256×256, batch one, 10 steps, 16 actions. Each worker ran one warmup per mode, six measured action-only calls per mode in rotating order and one separate video-enabled call per mode. Each video contains 17 frames at 20 fps (0.85 s). Before/after NumPy arrays matched byte for byte for each schedule. Streaming also matched synchronous HAS. Set RUN to the numeric worker ID, REVISION to the full SHA and run `python3 /out/timed.py` with the same mounted model and source and the request, reference arrays and input under /out.

First action is direct forward entry to the first loopback callback or synchronous return. Sampler timing starts before action preparation and ends at publisher finish entry or synchronous diffuse return. Drain measures remaining acknowledgements. Measurements on separate cards and revisions vary with load. This one input does not establish quality equivalence or closed-loop success. The [CPU reports](tests/) are separate from accelerator checks and upstream CI.

## Same-device regression control

The [default path comparison](default/) runs the ordinary policy with neither a profile nor a stream, using the same physical 910B1 sequentially for upstream merge base b29dddaef, model head 72466b834 and integration head 68337e10d. These three runs keep video decoding enabled. They each use one warmup and six repetitions with the same F0 checkpoint, input, seed, FP32, guidance 1, shift 1, ten steps and 16 actions. All measured action values match exactly, and the first measured raw video tensor and encoded video match across the three checkouts. The logged maximum and median wall times include decoding and are separate from the action-only table. The default does not support native profiles at the base, so the same-head HAS/stream switch isolates delivery. No speed or quality gain is claimed for the default path.
