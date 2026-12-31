import os,sys,json,time,math,contextlib
from pathlib import Path
import requests
base=Path('/out')
out=base/os.environ['RUN']
request=json.loads((base/'request.json').read_text())
url='http://127.0.0.1:8000/v1/videos'
if 'stream' in sys.argv:
    from vllm_omni.entrypoints.cosmos3.action_receiver import receive_actions
all_rows={}
for mode in sys.argv[1:]:
    options=dict(action_mode="policy",domain_name="libero",action_chunk_size=16,
                 policy_profile="libero10_native_constant_v1" if mode=="constant" else "libero10_native_nonstream_v1",
                 native_frame_size=[256]*4,return_video=False)
    events=[]
    def accept(i,row):
        events.append(dict(index=i,action=row))
    with receive_actions(39661,accept) if mode=="stream" else contextlib.nullcontext() as receiver:
        if receiver: options["action_stream"]=receiver.channel
        fields=dict(prompt=request['fields']['prompt'],size="256x256",num_frames=17,fps=20,num_inference_steps=10,
                    guidance_scale=1,flow_shift=1,seed=0,extra_params=json.dumps(options))
        with open(base/'input.png','rb') as image:
            response=requests.post(url,data=fields,files={"input_reference":image},timeout=60)
        print(mode,response.status_code,response.text[:200],flush=True)
        response.raise_for_status()
        created=response.json()
        job_url=url+'/'+created['id']
        deadline=time.monotonic()+300
        while time.monotonic()<deadline:
            response=requests.get(job_url,timeout=30)
            response.raise_for_status()
            job=response.json()
            if job['status'] in {'completed','failed','cancelled'}: break
            time.sleep(.05)
        assert job['status']=='completed',job.get('error')
        if receiver:receiver.verify(job)
        rows=job['action']['data']
        assert len(rows)==16 and all(len(r)==10 and all(math.isfinite(x) for x in r) for r in rows)
        if receiver:assert [e['index'] for e in events]==list(range(16)) and [e['action'] for e in events]==rows
        all_rows[mode]=rows
        (out/(mode+'.json')).write_text(json.dumps(dict(mode=mode,created=created,job=job,events=events),indent=2))
        print('verified',mode,job['status'],job['action']['shape'],len(events),flush=True)
if 'stream' in all_rows and 'has' in all_rows: assert all_rows['stream']==all_rows['has']
print('PASS')
