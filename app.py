import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import zipfile
import xml.etree.ElementTree as ET
import time
import math
import subprocess
import shutil
from pathlib import Path
from ultralytics import YOLO
import motmetrics as mm

st.set_page_config(
    page_title="Sistem Penghitungan dan Pelacakan Kendaraan",
    page_icon="🚗",
    layout="wide"
)

st.title("Sistem Penghitungan dan Pelacakan Kendaraan")
st.caption("YOLOv8m • OC-SORT • Line Crossing • Evaluasi MOTA dan IDF1")


@st.cache_resource
def load_model():
    return YOLO("yolov8m.pt")


def signed_distance(point, p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("Titik garis tidak boleh sama.")
    return (dx * (point[1] - p1[1]) - dy * (point[0] - p1[0])) / length


def box_corners(box):
    x1, y1, x2, y2 = map(int, box)
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def get_box_side(box, p1, p2, deadband):
    distances = [signed_distance(point, p1, p2) for point in box_corners(box)]
    if all(value > deadband for value in distances):
        return 1
    if all(value < -deadband for value in distances):
        return -1
    return 0


def box_intersects_gate(box, p1, p2):
    x1, y1, x2, y2 = map(int, box)
    rect = (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
    hit, _, _ = cv2.clipLine(rect, tuple(map(int, p1)), tuple(map(int, p2)))
    return hit


def read_ground_truth(uploaded_zip):
    with zipfile.ZipFile(uploaded_zip) as archive:
        xml_names = [
            name for name in archive.namelist()
            if name.lower().endswith(".xml")
        ]
        if not xml_names:
            raise ValueError("ZIP tidak berisi file XML.")
        root = ET.fromstring(archive.read(xml_names[0]))

    rows = []
    for track in root.findall("track"):
        track_id = int(track.get("id"))
        label = (track.get("label") or "").lower().strip()

        for box in track.findall("box"):
            if box.get("outside") == "1":
                continue
            rows.append({
                "frame": int(box.get("frame")),
                "track_id": track_id,
                "label": label,
                "xtl": float(box.get("xtl")),
                "ytl": float(box.get("ytl")),
                "xbr": float(box.get("xbr")),
                "ybr": float(box.get("ybr"))
            })

    if not rows:
        raise ValueError("Tidak ditemukan anotasi track/box pada XML.")

    gt = pd.DataFrame(rows)
    mapping = {
        "car": "mobil",
        "motorcycle": "motor",
        "motorbike": "motor",
        "mobil": "mobil",
        "motor": "motor"
    }
    gt["label"] = gt["label"].map(lambda value: mapping.get(value, value))
    gt = gt[gt["label"].isin(["mobil", "motor"])].copy()

    if gt.empty:
        raise ValueError("Anotasi XML tidak berisi label mobil atau motor.")
    return gt


def evaluate_tracking(pred, gt):
    gt = gt.copy()
    pred = pred.copy()

    if gt.empty:
        raise ValueError("Ground truth kendaraan kosong.")

    if gt["frame"].min() == 0 and not pred.empty and pred["frame"].min() == 1:
        gt["frame"] = gt["frame"] + 1

    accumulator = mm.MOTAccumulator(auto_id=False)
    frame_numbers = sorted(
        set(gt["frame"].astype(int)) |
        set(pred["frame"].astype(int))
    )

    for frame_number in frame_numbers:
        ground_frame = gt[gt["frame"] == frame_number].reset_index(drop=True)
        pred_frame = pred[pred["frame"] == frame_number].reset_index(drop=True)

        gt_ids = ground_frame["track_id"].astype(int).tolist()
        pred_ids = pred_frame["track_id"].astype(int).tolist()

        gt_boxes = ground_frame[["xtl", "ytl", "xbr", "ybr"]].to_numpy(dtype=float)
        pred_boxes = pred_frame[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)

        if len(gt_boxes):
            gt_boxes[:, 2:] -= gt_boxes[:, :2]
        if len(pred_boxes):
            pred_boxes[:, 2:] -= pred_boxes[:, :2]

        if len(ground_frame) and len(pred_frame):
            distances = mm.distances.iou_matrix(
                gt_boxes, pred_boxes, max_iou=0.5
            )
            for i in range(len(ground_frame)):
                for j in range(len(pred_frame)):
                    if ground_frame.loc[i, "label"] != pred_frame.loc[j, "kategori"]:
                        distances[i, j] = np.nan
        else:
            distances = np.empty((len(ground_frame), len(pred_frame)))
            distances[:] = np.nan

        accumulator.update(
            gt_ids, pred_ids, distances, frameid=int(frame_number)
        )

    metrics_handler = mm.metrics.create()
    return metrics_handler.compute(
        accumulator,
        metrics=[
            "num_frames", "num_objects", "num_matches", "num_misses",
            "num_false_positives", "num_switches", "mota", "idf1", "idp", "idr"
        ],
        name="YOLOv8 + OC-SORT"
    )


def convert_video_to_h264(input_path):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError(
            "FFmpeg tidak ditemukan. Tambahkan 'ffmpeg' pada packages.txt "
            "dan tunggu Streamlit selesai redeploy."
        )

    output_path = str(Path(input_path).with_name("hasil_tracking_h264.mp4"))
    command = [
        ffmpeg_path, "-y", "-i", str(input_path),
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", output_path
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=600
    )
    if result.returncode != 0 or not Path(output_path).exists():
        detail = result.stderr[-1200:] if result.stderr else "Tidak ada detail."
        raise RuntimeError(f"Konversi H.264 gagal: {detail}")
    return output_path


video_file = st.file_uploader(
    "Unggah video kendaraan",
    type=["mp4", "mov", "avi", "m4v"]
)
gt_file = st.file_uploader(
    "Unggah ZIP Ground Truth (Opsional)",
    type=["zip"],
    help="Unggah anotasi CVAT ZIP untuk menghitung MOTA, IDF1, dan ID Switch."
)

with st.expander("Pengaturan sistem", expanded=False):
    conf = st.number_input("Confidence", 0.05, 0.95, 0.25, 0.05)
    iou = st.number_input("IoU", 0.05, 0.95, 0.50, 0.05)
    imgsz = st.selectbox("Image size", [640, 768, 960], index=2)
    deadband = st.number_input("Deadband (piksel)", 0, 50, 8)
    max_frames = st.number_input(
        "Batas frame (0 = semua frame)", 0, 100000, 0, 100
    )

if video_file and st.button("Mulai deteksi, tracking, dan counting", type="primary"):
    suffix = Path(video_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_input:
        temp_input.write(video_file.getbuffer())
        input_path = temp_input.name

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        st.error("Video tidak dapat dibuka. Periksa format atau kondisi file.")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0 or width <= 0 or height <= 0:
        cap.release()
        st.error("Informasi video tidak terbaca dengan benar.")
        st.stop()

    frame_limit = total_frames if max_frames == 0 else min(total_frames, int(max_frames))

    # Koordinat garis menggunakan rasio dari konfigurasi notebook.
    p1 = (int(0.19 * width), int(0.65 * height))
    p2 = (int(0.46 * width), int(0.95 * height))

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_output:
        output_mp4v = temp_output.name

    writer = cv2.VideoWriter(
        output_mp4v,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        st.error("Gagal membuat video keluaran.")
        st.stop()

    try:
        model = load_model()

        # Ultralytics tidak selalu menyertakan konfigurasi OC-SORT.
        tracker_folder = Path(__import__("ultralytics").__file__).parent / "cfg" / "trackers"
        tracker_yaml = tracker_folder / "ocsort.yaml"

        if not tracker_yaml.exists():
            cap.release()
            writer.release()
            st.error(
                "File konfigurasi ocsort.yaml tidak ditemukan pada instalasi "
                "Ultralytics. Proses dihentikan agar aplikasi tidak keliru "
                "mengklaim memakai OC-SORT. Tracker perlu disesuaikan terlebih dahulu."
            )
            st.stop()

        counts = {"motor": 0, "mobil": 0}
        counted_ids = set()
        previous_boxes = {}
        prediction_rows = []

        progress = st.progress(0)
        status = st.empty()
        start_time = time.time()
        processed_frames = 0

        for frame_number in range(1, frame_limit + 1):
            ok, frame = cap.read()
            if not ok:
                break

            result = model.track(
                source=frame,
                persist=True,
                tracker=str(tracker_yaml),
                classes=[2, 3],
                conf=float(conf),
                iou=float(iou),
                imgsz=int(imgsz),
                device="cpu",
                verbose=False
            )[0]

            cv2.line(frame, p1, p2, (0, 255, 0), 4)
            cv2.putText(
                frame, "Garis Hitung", (p1[0], max(25, p1[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.int().cpu().tolist()
                class_ids = result.boxes.cls.int().cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()

                for box, track_id, class_id, score in zip(
                    boxes, track_ids, class_ids, scores
                ):
                    category = (
                        "motor" if class_id == 3
                        else "mobil" if class_id == 2
                        else None
                    )
                    if category is None:
                        continue

                    x1, y1, x2, y2 = map(int, box)
                    current_box = (x1, y1, x2, y2)

                    if track_id not in counted_ids and track_id in previous_boxes:
                        old_side = get_box_side(
                            previous_boxes[track_id], p1, p2, deadband
                        )
                        if old_side != 0 and box_intersects_gate(current_box, p1, p2):
                            counts[category] += 1
                            counted_ids.add(track_id)

                    previous_boxes[track_id] = current_box
                    prediction_rows.append({
                        "frame": frame_number,
                        "track_id": track_id,
                        "kategori": category,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2
                    })

                    color = (255, 140, 0) if category == "motor" else (0, 220, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame, f"{category} ID:{track_id} {score:.2f}",
                        (x1, max(25, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                    )

            cv2.putText(
                frame, f"Motor: {counts['motor']}", (30, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Mobil: {counts['mobil']}", (30, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Total: {counts['motor'] + counts['mobil']}", (30, 101),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )

            writer.write(frame)
            processed_frames = frame_number

            if frame_number % 5 == 0 or frame_number == frame_limit:
                progress.progress(min(frame_number / frame_limit, 1.0))
                status.write(f"Memproses frame {frame_number}/{frame_limit}")

        cap.release()
        writer.release()

        if processed_frames == 0:
            st.error("Tidak ada frame yang berhasil diproses.")
            st.stop()

        predictions = pd.DataFrame(
            prediction_rows,
            columns=["frame", "track_id", "kategori", "x1", "y1", "x2", "y2"]
        )

        st.success(
            f"Pemrosesan selesai: {processed_frames} frame dalam "
            f"{time.time() - start_time:.1f} detik."
        )

        # Bagian hasil penghitungan: angka hanya berasal dari line crossing.
        st.subheader("Hasil Penghitungan Kendaraan")
        st.caption("Metode penghitungan: Garis Hitung (Line Crossing)")

        st.info(
            "Penghitungan kendaraan dilakukan berdasarkan garis hitung "
            "(counting line) virtual yang telah ditentukan pada video. "
            "Kendaraan hanya akan tercatat apabila memenuhi kondisi melewati "
            "garis tersebut. Oleh karena itu, jumlah kendaraan yang dihitung "
            "dapat berbeda dengan jumlah kendaraan yang terlihat atau berhasil "
            "dilacak pada video."
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Sepeda motor", counts["motor"])
        col2.metric("Mobil", counts["mobil"])
        col3.metric("Total kendaraan", counts["motor"] + counts["mobil"])

        st.divider()

        # Bagian hasil pelacakan: menampilkan objek, bounding box, ID, dan kategori.
        st.subheader("Hasil Pelacakan Kendaraan")
        st.caption("Metode deteksi dan pelacakan: YOLOv8m + OC-SORT")

        st.write(
            "Bagian ini menampilkan kendaraan yang terdeteksi dan dilacak "
            "pada setiap frame video. Bounding box menunjukkan posisi kendaraan, "
            "ID menunjukkan identitas objek selama proses pelacakan, sedangkan "
            "label menunjukkan jenis kendaraan yang terdeteksi."
        )
        st.caption(
            "Garis berwarna hijau pada video merupakan garis hitung virtual "
            "yang digunakan sebagai acuan dalam proses penghitungan kendaraan."
        )

        with st.spinner("Mengonversi video agar kompatibel dengan browser..."):
            h264_path = convert_video_to_h264(output_mp4v)

        with open(h264_path, "rb") as video_handle:
            video_bytes = video_handle.read()
        st.video(video_bytes)

        st.download_button(
            "Unduh video hasil",
            data=video_bytes,
            file_name="hasil_tracking.mp4",
            mime="video/mp4"
        )
        st.download_button(
            "Unduh data tracking CSV",
            data=predictions.to_csv(index=False).encode("utf-8"),
            file_name="hasil_tracking.csv",
            mime="text/csv"
        )

        if gt_file is not None:
            try:
                ground_truth = read_ground_truth(gt_file)
                st.subheader("Evaluasi tracking")
                summary = evaluate_tracking(predictions, ground_truth)
                values = summary.iloc[0]

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("MOTA", f"{values['mota'] * 100:.2f}%")
                metric2.metric("IDF1", f"{values['idf1'] * 100:.2f}%")
                metric3.metric("ID Switch", int(values["num_switches"]))

                st.dataframe(
                    pd.DataFrame({
                        "Metrik": [
                            "Frames", "Objects", "Matches", "Misses (FN)",
                            "False Positives", "ID Switch", "IDP", "IDR"
                        ],
                        "Hasil": [
                            int(values["num_frames"]),
                            int(values["num_objects"]),
                            int(values["num_matches"]),
                            int(values["num_misses"]),
                            int(values["num_false_positives"]),
                            int(values["num_switches"]),
                            f"{values['idp'] * 100:.2f}%",
                            f"{values['idr'] * 100:.2f}%"
                        ]
                    }),
                    use_container_width=True
                )
                st.download_button(
                    "Unduh hasil evaluasi CSV",
                    data=summary.to_csv().encode("utf-8"),
                    file_name="evaluasi_tracking.csv",
                    mime="text/csv"
                )
            except Exception as error:
                st.error(f"Evaluasi gagal: {error}")
        else:
            st.info(
                "Ground Truth tidak diunggah. Deteksi, tracking, dan counting "
                "tetap dapat ditampilkan, tetapi MOTA, IDF1, dan ID Switch "
                "tidak dihitung."
            )

    except Exception as error:
        cap.release()
        writer.release()
        st.exception(error)

elif not video_file:
    st.info("Unggah video terlebih dahulu. Ground Truth bersifat opsional.")
