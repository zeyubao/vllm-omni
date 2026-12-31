"""Launch two real Gloo ranks and check both reject a stream before model evaluation."""
from datetime import timedelta
from pathlib import Path
import tempfile
import torch.distributed as dist
from torch.multiprocessing import spawn

def check(rank, path):
    from tests.diffusion.models.cosmos3.test_has_pipeline import Harness, denoise
    dist.init_process_group("gloo", init_method=path, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        sampler=Harness()
        try:
            denoise(sampler,stream={"version":1,"token":"a"*32})
        except ValueError as e:
            assert "single distributed rank" in str(e), str(e)
            assert not sampler.calls
        else:
            raise AssertionError("stream accepted")
        print("Rank",rank,"rejected stream before sampling",flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        spawn(check,args=((Path(tmp)/"store").as_uri(),), nprocs=2, join=True)
