from pathlib import Path
import tempfile
import json
import time
import sys
# Prefer the user's existing Windows OpenCV 4 installation.
local_cv = Path(__file__).resolve().parent / "opencv4"
if sys.platform == "win32" and local_cv.is_dir():
    sys.path.insert(0, str(local_cv))
import cv2
import numpy as np
import streamlit as st
import torch
from torch import nn
from torch.nn import functional as F
from recognition import match

st.set_page_config(page_title="Face Lab", layout="wide")
root = Path(__file__).resolve().parent
gallery_file = Path.home() / ".facelab_webcam_v2.json"

# Same layer names and sizes as the original training notebook.
class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs in [(3,16),(16,32),(32,64),(64,128)]:
            layers.extend([nn.Conv2d(inputs, outputs, 3, padding=1),
                           nn.ReLU(), nn.MaxPool2d(2)])
        layers.append(nn.AdaptiveAvgPool2d((4,4)))
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(128*4*4, 128)

    def forward(self, x):
        features = self.features(x).flatten(1)
        return F.normalize(self.fc(features), dim=1)

@st.cache_resource
def load_model(modified):
    model = SiameseNetwork()
    weights = torch.load(root / "final_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval()

st.title("Face Lab")
try:
    stamp = (root / "final_model.pth").stat().st_mtime_ns
    model = load_model(stamp)
    config = json.loads((root / "model_config.json").read_text())
    if config.get("identification_method") != "nearest":
        st.warning("Using the 20-epoch nearest-neighbour baseline (0.36). Check your config.")
        limit = 0.36
    else:
        limit = float(config["identification_threshold"])
    gallery = json.loads(gallery_file.read_text()) if gallery_file.exists() else {}
except Exception as error:
    st.error("Check final_model.pth, model_config.json and the gallery. " + str(error))
    st.stop()

if not hasattr(cv2, "CascadeClassifier"):
    st.error("OpenCV 4 is required. Put this app next to your original opencv4 folder.")
    st.stop()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
mode = st.sidebar.radio("Workspace", ["Enrol", "Gallery", "Image", "Video", "Live webcam"])
if detector.empty():
    st.error("OpenCV face detector XML missing.")
    st.stop()
limit = st.sidebar.slider("Identification cutoff", 0.0, 2.0, float(limit), 0.01,
    help="Higher cutoffs may accept strangers. This control only affects the current session.")
if limit != config.get("identification_threshold"):
    st.sidebar.warning("Experimental cutoff. Test with unenrolled volunteers too.")
if mode in ("Enrol","Live webcam"):
    camera = st.sidebar.selectbox("Camera index", [0,1,2])
st.sidebar.metric("Enrolled people", len(gallery))
st.sidebar.caption(f"Nearest reference · squared distance ≤ {limit:.4f}")
skip = st.sidebar.slider("Recognize every Nth frame", 2, 4, 3)
st.sidebar.caption("Local classroom demo. Use only with permission. Matches can be wrong.")

def save_gallery():
    gallery_file.write_text(json.dumps(gallery))
    st.rerun()

def read_image(upload):
    return cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)

def resize_frame(frame):
    h,w = frame.shape[:2]
    if w > 800:
        return cv2.resize(frame, (800,round(h*800/w)), interpolation=cv2.INTER_AREA)
    return frame

def faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(cv2.equalizeHist(gray), 1.1, 5, minSize=(60,60))
    found = []
    for x,y,w,h in boxes:
        # Approximate the taller central face region used in LFW before resizing.
        left = max(0, x + round(.055*w))
        right = min(frame.shape[1], x + round(.945*w))
        top = max(0, y - round(.04*h))
        bottom = min(frame.shape[0], y + round(1.06*h))
        crop = frame[top:bottom, left:right]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2,0,1).float() / 255
        batch = F.interpolate(tensor[None], size=(128,128), mode="bilinear",
                              align_corners=False, antialias=True)
        with torch.inference_mode():
            # Average the original and mirrored views, then restore unit norm.
            views = torch.cat([batch, batch.flip(3)])
            vector = F.normalize(model(views).mean(0),dim=0).numpy()
        found.append(((x,y,w,h), vector))
    return found

def annotate(frame, previous, refresh):
    if refresh:
        previous = []
        for box, vector in faces(frame):
            name, distance = match(vector, gallery, limit)
            label = name if distance is None else f"{name}  {distance:.3f}"
            previous.append((box, label))
    # Keep the last boxes visible between recognition frames.
    for (x,y,w,h), label in previous:
        color = (0,175,255) if label.startswith("Unknown") else (120,235,60)
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, label, (x,max(20,y-6)), cv2.FONT_HERSHEY_SIMPLEX, .55,color,2)
    return previous

st.subheader(mode)
if mode != "Enrol" and not gallery:
    st.info("Your new gallery is empty. Open Enrol to add webcam references first.")
if mode == "Enrol":
    st.caption("Use several clear, front-facing photos. Embeddings are saved locally.")
    name = st.text_input("Name").strip()
    uploads = st.file_uploader("Reference photos", ["jpg","jpeg","png"], accept_multiple_files=True)
    consent = st.checkbox("I have permission to enrol this person.")
    st.write("For webcam testing, look at the camera and turn slightly left and right during capture.")
    capture = st.button("Capture 10 webcam references", type="primary")
    upload = st.button("Add uploaded photos")
    if capture or upload:
        if not name or name.lower()=="unknown" or not consent:
            st.error("Enter a name and confirm permission.")
        else:
            added = []
            if capture:
                cap = cv2.VideoCapture(camera)
                preview, message = st.empty(), st.empty()
                start = time.monotonic()
                last = start
                try:
                    while cap.isOpened() and len(added)<10 and time.monotonic()-start<22:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        frame = resize_frame(frame)
                        now = time.monotonic()
                        if now-last >= .65:
                            last = now
                            found = faces(frame)
                            if len(found)==1 and found[0][0][2]>=95:
                                added.append(found[0][1].tolist())
                                message.write(f"Captured {len(added)}/10. Change your angle slightly.")
                            else:
                                message.write("Move closer. Keep just one face in view.")
                        preview.image(frame, channels="BGR")
                finally:
                    cap.release()
                preview.empty()
                if not added:
                    st.error("No usable frames. Check camera index, lighting and permissions.")
            else:
                for photo in uploads:
                    frame = read_image(photo)
                    found = faces(resize_frame(frame)) if frame is not None else []
                    if len(found)==1:
                        added.append(found[0][1].tolist())
                if not added:
                    st.error("Choose clear photos with one face in each.")
            if added:
                key = next((k for k in gallery if k.casefold()==name.casefold()), name)
                gallery.setdefault(key, []).extend(added)
                st.session_state.notice = f"Added {len(added)} references for {key}."
                save_gallery()
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
elif mode == "Gallery":
    if not gallery:
        st.info("No enrolled people yet.")
    for name in list(gallery):
        st.text(f"{name} · {len(gallery[name])} references")
        if st.button("Delete " + name):
            del gallery[name]
            save_gallery()
elif mode == "Image":
    photo = st.file_uploader("Test photo", ["jpg","jpeg","png"])
    if photo:
        frame = read_image(photo)
        if frame is None:
            st.error("Unable to read this image.")
        else:
            frame = resize_frame(frame)
            start = time.perf_counter()
            boxes = annotate(frame, [], True)
            st.caption(f"{len(boxes)} faces · {(time.perf_counter()-start)*1000:.0f} ms")
            if not boxes:
                st.warning("No face detected.")
            st.image(frame, channels="BGR")
else:
    live = mode == "Live webcam"
    video = None if live else st.file_uploader("Video", ["mp4","avi","mov"])
    run = st.toggle("Start / stop", disabled=not live and not video)
    if run:
        with tempfile.TemporaryDirectory() as folder:
            source = camera if live else 0
            if video:
                source = str(Path(folder) / ("clip"+Path(video.name).suffix))
                Path(source).write_bytes(video.getbuffer())
            cap = cv2.VideoCapture(source)
            screen = st.empty()
            status = st.empty()
            previous = []
            count = 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            try:
                while cap.isOpened():
                    start = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame = resize_frame(frame)
                    previous = annotate(frame, previous, count % skip == 0)
                    latency = time.perf_counter()-start
                    screen.image(frame, channels="BGR")
                    count += 1
                    if not live:
                        time.sleep(max(0,1/fps-(time.perf_counter()-start)))
                    status.caption(f"{len(previous)} faces · {latency*1000:.0f} ms processing · {1/max(time.perf_counter()-start,0.001):.1f} FPS")
            finally:
                cap.release()
            if not count:
                st.error("Camera or video unavailable. Check permissions and file format.")
            elif not live:
                st.success("Playback complete. Toggle off and on to replay.")
