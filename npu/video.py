from pathlib import Path
import av, numpy as np
for group in ['timed-0','timed-1','timed-2']:
 for mode in ['constant','has','stream']:
  root=Path('/out')/group
  frames=np.load(root/f'{mode}-video.npy')[0].transpose(1,2,3,0)
  frames=np.rint((frames+1)*127.5).clip(0,255).astype('uint8')
  path=root/f'{mode}.mp4'
  with av.open(str(path),'w') as o:
   stream=o.add_stream('libx264',rate=20)
   stream.width,stream.height,stream.pix_fmt=256,256,'yuv420p'
   for frame in frames:
    for packet in stream.encode(av.VideoFrame.from_ndarray(frame,format='rgb24')):o.mux(packet)
   for packet in stream.encode():o.mux(packet)
  with av.open(str(path)) as v:
   assert v.streams.video[0].average_rate==20 and len(list(v.decode(video=0)))==17
  print(group,mode,path.stat().st_size)
