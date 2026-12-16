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
st.caption("YOLOv8m • Pelacakan kendaraan • Line Crossing • Evaluasi MOTA dan IDF1")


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
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def get_box_side(box, p1, p2, deadband):
    distances = [signed_distance(pt, p1, p2) for pt in box_corners(box)]
    if all(d > deadband for d in distances):
        return 1
    if all(d < -deadband for d in distances):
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
