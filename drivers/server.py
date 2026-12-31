import asyncio,uvicorn,os
from pathlib import Path
from types import SimpleNamespace
from multiprocessing.connection import Client
import multiprocessing
multiprocessing.current_process().authkey=Path("/tmp/c3-secret").read_bytes()
from fastapi import FastAPI
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.serving_video import OmniOpenAIServingVideo
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

def evaluate(request):
    with Client("/tmp/cosmos3-worker.sock",family="AF_UNIX",authkey=Path("/tmp/c3-secret").read_bytes()) as conn:
        conn.send(request)
        ok,payload=conn.recv()
        if not ok:
            raise RuntimeError(payload)
        return SimpleNamespace(multimodal_output=payload, stage_durations={}, peak_memory_mb=0., custom_output={}, images=[])

class LocalEngine:
    model_class_name = "Cosmos3OmniPipeline"
    stage_configs = [SimpleNamespace(stage_type="diffusion",final_output=True,final_output_type="video",
                                    engine_args=SimpleNamespace(model_class_name=model_class_name))]
    default_sampling_params_list = [OmniDiffusionSamplingParams()]
    def get_diffusion_od_config(self):
        return SimpleNamespace(model="/model",model_class_name=self.model_class_name,model_config={"guardrails":False})
    async def generate(self, prompt, request_id, sampling_params_list):
        yield await asyncio.to_thread(evaluate, (prompt,request_id,sampling_params_list[0]))
    async def abort(self,*args,**kwargs):
        pass

app=FastAPI()
app.state.api_server_count=1
app.state.openai_serving_video=OmniOpenAIServingVideo.for_diffusion(diffusion_engine=LocalEngine(),model_name="F0")
app.include_router(api_server.router)
uvicorn.run(app,host="127.0.0.1",port=8000,access_log=False)
