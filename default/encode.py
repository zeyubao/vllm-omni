from pathlib import Path
import numpy as np,av
for directory in Path('/out').iterdir():
 if not directory.is_dir():continue
 a=np.load(directory/'r0-default.npy')
 assert a.shape==(1,3,17,256,256) and np.isfinite(a).all()
 frames=np.rint((a[0].transpose(1,2,3,0)+1)*127.5).clip(0,255).astype('uint8')
 out=directory/'default.mp4'
 with av.open(str(out),'w') as v:
  st=v.add_stream('libx264',rate=20)
  st.width,st.height,st.pix_fmt=256,256,'yuv420p'
  for x in frames:
   for pkt in st.encode(av.VideoFrame.from_ndarray(x,format='rgb24')):v.mux(pkt)
  for pkt in st.encode():v.mux(pkt)
 with av.open(str(out)) as v:
  assert v.streams.video[0].average_rate==20 and len(list(v.decode(video=0)))==17
 print(directory.name,out.stat().st_size)
