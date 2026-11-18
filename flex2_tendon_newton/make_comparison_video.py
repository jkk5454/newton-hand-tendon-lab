"""Label and combine OVRTX renders of measured simulation trajectories."""
import json
import subprocess
import imageio.v2 as imageio
import imageio_ffmpeg
from common import ROOT


def main():
    out=ROOT/'outputs';ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    left=out/'flex2_official_isaacsim_ovrtx.mp4';right=out/'flex2_tendon_ovrtx.mp4'
    video=out/'flex2_comparison_ovrtx.mp4'
    # Keep the whole hand / wrist sweep; remove unused horizontal background.
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    labels=('Official PhysX - recorded states','Newton VBD + Bowden - recorded states')
    filters=[]
    for i,label in enumerate(labels):
        filters.append(f"[{i}:v]crop=600:800:260:0,drawtext=fontfile={font}:text='{label}':"
                       f"fontcolor=white:fontsize=22:x=(w-tw)/2:y=30[v{i}]")
    filters.append('[v0][v1]hstack=inputs=2[v]')
    subprocess.run([ffmpeg,'-y','-loglevel','warning','-i',str(left),'-i',str(right),
        '-filter_complex',';'.join(filters),'-map','[v]','-c:v','libx264','-crf','18',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
    reader=imageio.get_reader(video)
    for frame in (0,119,239,419):
        imageio.imwrite(out/f'comparison_{frame:04d}.png',reader.get_data(frame))
    reader.close()
    video.with_suffix('.render.json').write_text(json.dumps({
        'sources':[str(left),str(right)],'measured_q_replay':True,'physics_resimulation':False,
        'labels':labels,'fps':30,'frames':600,'duration_seconds':20,
        'renderer':'OVRTX (source frames); ffmpeg composition only'},indent=2))
    print(video)


if __name__=='__main__':main()
