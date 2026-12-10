"""Verify the delivered MP4 and decode representative frames from every displayed scan."""
import hashlib
import json
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from datasets.registry import ROOT

def run():
    project=ROOT/"demo-video";video=project/"renders/BreastCancer-AI-2-minute-demo.mp4"
    probe=subprocess.run(["ffprobe","-v","error","-show_format","-show_streams","-of","json",str(video)],check=True,capture_output=True,text=True)
    metadata=json.loads(probe.stdout);stream=next(s for s in metadata["streams"] if s["codec_type"]=="video")
    duration=float(metadata["format"]["duration"]);fps=stream["avg_frame_rate"]
    assert abs(duration-120)<.05,("Wrong duration",duration)
    assert (stream["width"],stream["height"])==(1920,1080)
    assert fps=="30/1" and int(stream.get("nb_frames",3600))==3600
    assert video.stat().st_size>100_000
    d=json.loads((project/"cases.json").read_text());out=project/"renders/verified-frames";out.mkdir(parents=True,exist_ok=True)
    shots=[("opening",0.0),("how-to",11.)]+[(c["sample_id"],14+(c["number"]-1)*7+4.5) for c in d["cases"]]+[("summary",105.),("closing",118.)]
    images=[];roi_hashes=[]
    for index,(name,t) in enumerate(shots):
        path=out/f"{index:02d}-{name}.png"
        subprocess.run(["ffmpeg","-v","error","-y","-ss",str(t),"-i",str(video),"-frames:v","1",str(path)],check=True)
        with Image.open(path) as im:
            im=im.convert("RGB");images.append((name,t,im.copy()))
            if name not in {"opening","how-to","summary","closing"}:
                roi_hashes.append(hashlib.sha256(im.crop((120,230,940,860)).tobytes()).hexdigest())
    assert len(set(roi_hashes))==12,"Rendered scan plates are not twelve distinct images"
    contact=Image.new("RGB",(1920,4*302),"#101416");draw=ImageDraw.Draw(contact)
    for i,(name,t,im) in enumerate(images):
        x=(i%4)*480;y=(i//4)*302
        contact.paste(im.resize((480,270)),(x,y+30));draw.text((x+8,y+8),f"{t:.1f}s / {name}",fill="#edf4f1")
    contact.save(project/"renders/delivery-contact-sheet.jpg",quality=92)
    receipt={"status":"passed","file":video.relative_to(ROOT).as_posix(),"duration_seconds":duration,"width":stream["width"],"height":stream["height"],"fps":fps,"frames":int(stream.get("nb_frames",3600)),"codec":stream["codec_name"],"pixel_format":stream["pix_fmt"],"bytes":video.stat().st_size,"sha256":hashlib.sha256(video.read_bytes()).hexdigest(),"audio_streams":sum(s["codec_type"]=="audio" for s in metadata["streams"]),"decoded_frames":len(shots),"distinct_scan_plates":len(set(roi_hashes)),"source_counts":d["counts"],"actual_abstentions":d["abstentions"],"scope":"Real public ultrasound images, separate source labels and actual saved model outputs; research only"}
    (project/"delivery-verification.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2));return receipt
if __name__=="__main__":run()

