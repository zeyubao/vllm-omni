import json
import time

import requests

from vllm_omni.entrypoints.cosmos3.action_receiver import receive_actions

url = "http://127.0.0.1:8000/v1/videos"
with receive_actions(39661, lambda i, row: print(i, row, flush=True)) as receiver:
    extra = dict(
        action_mode="policy", domain_name="libero", action_chunk_size=16,
        policy_profile="libero10_native_nonstream_v1", native_frame_size=[256] * 4,
        action_stream=receiver.channel, return_video=False,
    )
    fields = dict(
        prompt="Place the bowl on the plate.", size="256x256", num_frames=17,
        fps=20, num_inference_steps=10, guidance_scale=1, flow_shift=1, seed=0,
        extra_params=json.dumps(extra),
    )
    with open("input.png", "rb") as image:
        response = requests.post(url, data=fields, files={"input_reference": image}, timeout=60)
    response.raise_for_status()
    job_url = url + "/" + response.json()["id"]
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        response = requests.get(job_url, timeout=30)
        response.raise_for_status()
        job = response.json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            receiver.verify(job)
            break
        time.sleep(0.05)
    else:
        raise TimeoutError(job_url)
