import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import zipfile
import xml.etree.ElementTree as ET
import time
import math
from pathlib import Path
from ultralytics import YOLO
import motmetrics as mm

st.set_page_config(page_title="Sistem Penghitungan dan Pelacakan Kendaraan",
                   page_icon="🚗", layout="wide")

st.title("Sistem Penghitungan dan Pelacakan Kendaraan")
st.caption("YOLOv8m • OC-SORT • Line Crossing • Evaluasi MOTA dan IDF1")

st.warning(
    "Pemrosesan video 132 MB dengan YOLOv8m dan imgsz 960 dapat melebihi "
    "batas memori/waktu Streamlit Cloud gratis. Uji terlebih dahulu dengan "
    "video pendek atau gunakan komputer lokal. Jangan menganggap hasil "
    "parsial sebagai hasil penelitian."
)

@st.cache_resource
def load_model():
    return YOLO("yolov8m.pt")

def signed_distance(point, p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("Titik garis tidak boleh sama.")
    return (dx * (point[1] - p1[1]) - dy * (point[0] - p1[0])) / length

def box_corners(box):
    x1, y1, x2, y2 = map(int, box)
    return [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]

def get_box_side(box, p1, p2, deadband):
    ds = [signed_distance(pt, p1, p2) for pt in box_corners(box)]
    if all(d > deadband for d in ds):
        return 1
    if all(d < -deadband for d in ds):
        return -1
    return 0

def box_intersects_gate(box, p1, p2):
    x1, y1, x2, y2 = map(int, box)
    rect = (x1, y1, max(1, x2-x1), max(1, y2-y1))
    hit, _, _ = cv2.clipLine(rect, tuple(map(int,p1)), tuple(map(int,p2)))
    return hit

def read_ground_truth(uploaded_zip):
    with zipfile.ZipFile(uploaded_zip) as z:
        names = z.namelist()
        xml_names = [n for n in names if n.lower().endswith(".xml")]
        if not xml_names:
            raise ValueError("ZIP tidak berisi file XML.")
        root = ET.fromstring(z.read(xml_names[0]))

    rows = []
    # Format CVAT track/box (sesuai notebook)
    for track in root.findall("track"):
        tid = int(track.get("id"))
        label = (track.get("label") or "").lower().strip()
        for box in track.findall("box"):
            if box.get("outside") == "1":
                continue
            rows.append({
                "frame": int(box.get("frame")), "track_id": tid,
                "label": label, "xtl": float(box.get("xtl")),
                "ytl": float(box.get("ytl")), "xbr": float(box.get("xbr")),
                "ybr": float(box.get("ybr"))
            })
    if not rows:
        raise ValueError("Tidak ditemukan anotasi track/box pada XML.")
    gt = pd.DataFrame(rows)
    mapping = {"car":"mobil", "motorcycle":"motor", "motorbike":"motor",
               "mobil":"mobil", "motor":"motor"}
    gt["label"] = gt["label"].map(lambda x: mapping.get(x, x))
    return gt[gt["label"].isin(["mobil","motor"])].copy()

def evaluate_tracking(pred, gt):
    gt = gt.copy()
    pred = pred.copy()
    if gt.empty:
        raise ValueError("Ground truth kendaraan kosong.")
    if gt["frame"].min() == 0 and pred["frame"].min() == 1:
        gt["frame"] += 1
    acc = mm.MOTAccumulator(auto_id=False)
    frames = sorted(set(gt.frame.astype(int)) | set(pred.frame.astype(int)))
    for f in frames:
        g = gt[gt.frame == f].reset_index(drop=True)
        p = pred[pred.frame == f].reset_index(drop=True)
        g_ids, p_ids = g.track_id.astype(int).tolist(), p.track_id.astype(int).tolist()
        gb = g[["xtl","ytl","xbr","ybr"]].to_numpy(float)
        pb = p[["x1","y1","x2","y2"]].to_numpy(float)
        if len(gb): gb[:,2:] -= gb[:,:2]
        if len(pb): pb[:,2:] -= pb[:,:2]
        if len(g) and len(p):
            dist = mm.distances.iou_matrix(gb, pb, max_iou=0.5)
            for i in range(len(g)):
                for j in range(len(p)):
                    if g.loc[i,"label"] != p.loc[j,"kategori"]:
                        dist[i,j] = np.nan
        else:
            dist = np.empty((len(g),len(p))); dist[:] = np.nan
        acc.update(g_ids, p_ids, dist, frameid=int(f))
    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=[
        "num_frames","num_objects","num_matches","num_misses",
        "num_false_positives","num_switches","mota","idf1","idp","idr"
    ], name="YOLOv8 + OC-SORT")
    return summary

video_file = st.file_uploader("Unggah video kendaraan", type=["mp4","mov","avi","m4v"])
gt_file = st.file_uploader("Unggah ground truth (gk.zip)", type=["zip"])

with st.expander("Pengaturan sistem", expanded=False):
    conf = st.number_input("Confidence", 0.05, 0.95, 0.25, 0.05)
    iou = st.number_input("IoU", 0.05, 0.95, 0.50, 0.05)
    imgsz = st.selectbox("Image size", [640, 768, 960], index=2)
    deadband = st.number_input("Deadband (piksel)", 0, 50, 8)
    max_frames = st.number_input("Batas frame (0 = semua frame)", 0, 100000, 0, 100)

if video_file and st.button("Mulai deteksi, tracking, dan counting", type="primary"):
    temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=Path(video_file.name).suffix)
    temp_in.write(video_file.getbuffer()); temp_in.close()
    cap = cv2.VideoCapture(temp_in.name)
    if not cap.isOpened():
        st.error("Video tidak dapat dibuka."); st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = total if max_frames == 0 else min(total, int(max_frames))

    # Koordinat garis mengikuti notebook: fraksi lebar/tinggi.
    p1 = (int(0.19*width), int(0.65*height))
    p2 = (int(0.46*width), int(0.95*height))

    out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    out_file.close()
    writer = cv2.VideoWriter(out_file.name, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width,height))
    if not writer.isOpened():
        cap.release(); st.error("Gagal membuat video keluaran."); st.stop()

    try:
        model = load_model()
        # Pastikan konfigurasi tracker OC-SORT tersedia di versi Ultralytics.
        tracker_yaml = Path(__import__("ultralytics").__file__).parent / "cfg" / "trackers" / "ocsort.yaml"
        if not tracker_yaml.exists():
            st.error("File ocsort.yaml tidak tersedia pada versi Ultralytics yang terpasang. Perlu penyesuaian dependensi/tracker.")
            cap.release(); writer.release(); st.stop()

        counts = {"motor":0, "mobil":0}
        counted_ids = set()
        previous = {}
        pred_rows = []
        progress = st.progress(0)
        status = st.empty()
        start = time.time()

        for frame_no in range(1, limit+1):
            ok, frame = cap.read()
            if not ok: break
            result = model.track(source=frame, persist=True, tracker=str(tracker_yaml),
                                 classes=[2,3], conf=float(conf), iou=float(iou),
                                 imgsz=int(imgsz), device="cpu", verbose=False)[0]
            cv2.line(frame, p1, p2, (0,255,0), 4)
            cv2.putText(frame, "Garis", (p1[0], max(25,p1[1]-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                for box, tid, cls_id, score in zip(boxes,ids,classes,scores):
                    category = "motor" if cls_id == 3 else "mobil" if cls_id == 2 else None
                    if category is None: continue
                    x1,y1,x2,y2 = map(int,box)
                    current = (x1,y1,x2,y2)
                    if tid not in counted_ids and tid in previous:
                        old_side = get_box_side(previous[tid],p1,p2,deadband)
                        intersects = box_intersects_gate(current,p1,p2)
                        if old_side != 0 and intersects:
                            counts[category] += 1
                            counted_ids.add(tid)
                    previous[tid] = current
                    pred_rows.append({"frame":frame_no,"track_id":tid,"kategori":category,
                                      "x1":x1,"y1":y1,"x2":x2,"y2":y2})
                    color = (255,140,0) if category=="motor" else (0,220,0)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    cv2.putText(frame,f"{category} ID:{tid} {score:.2f}",
                                (x1,max(25,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)

            total_count = counts["motor"] + counts["mobil"]
            cv2.putText(frame,f"Motor: {counts['motor']}",(30,35),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
            cv2.putText(frame,f"Mobil: {counts['mobil']}",(30,68),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
            cv2.putText(frame,f"Total: {total_count}",(30,101),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
            writer.write(frame)
            if frame_no % 5 == 0 or frame_no == limit:
                progress.progress(min(frame_no/limit,1.0))
                status.write(f"Memproses frame {frame_no}/{limit}")
        cap.release(); writer.release()
        pred = pd.DataFrame(pred_rows, columns=["frame","track_id","kategori","x1","y1","x2","y2"])
        st.success(f"Pemrosesan selesai dalam {time.time()-start:.1f} detik.")
        c1,c2,c3 = st.columns(3)
        c1.metric("Sepeda motor",counts["motor"])
        c2.metric("Mobil",counts["mobil"])
        c3.metric("Total kendaraan",counts["motor"]+counts["mobil"])
        st.subheader("Video hasil deteksi dan pelacakan")
        st.video(out_file.name)
        st.download_button("Unduh video hasil",open(out_file.name,"rb"),
                           file_name="hasil_tracking.mp4",mime="video/mp4")
        st.download_button("Unduh data tracking CSV",pred.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_tracking.csv",mime="text/csv")

        if gt_file:
            try:
                gt = read_ground_truth(gt_file)
                st.subheader("Evaluasi tracking")
                summary = evaluate_tracking(pred,gt)
                vals = summary.iloc[0]
                a,b,c = st.columns(3)
                a.metric("MOTA",f"{vals['mota']*100:.2f}%")
                b.metric("IDF1",f"{vals['idf1']*100:.2f}%")
                c.metric("ID Switch",int(vals["num_switches"]))
                st.dataframe(pd.DataFrame({
                    "Metrik":["Frames","Objects","Matches","Misses (FN)","False Positives","ID Switch","IDP","IDR"],
                    "Hasil":[int(vals["num_frames"]),int(vals["num_objects"]),int(vals["num_matches"]),
                             int(vals["num_misses"]),int(vals["num_false_positives"]),int(vals["num_switches"]),
                             f"{vals['idp']*100:.2f}%",f"{vals['idr']*100:.2f}%"]
                }),use_container_width=True)
                st.download_button("Unduh hasil evaluasi CSV",
                                   summary.to_csv().encode("utf-8"),
                                   file_name="evaluasi_tracking.csv",mime="text/csv")
            except Exception as e:
                st.error(f"Evaluasi gagal: {e}")
        else:
            st.info("Unggah gk.zip sebelum menjalankan proses jika ingin menghitung MOTA, IDF1, dan ID Switch.")
    except Exception as e:
        cap.release(); writer.release()
        st.exception(e)
elif not video_file:
    st.info("Unggah video terlebih dahulu. Untuk evaluasi tracking, unggah juga gk.zip.")
