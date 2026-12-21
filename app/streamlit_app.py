"""Local review UI for Dal training archives; no data is uploaded by this app."""
from __future__ import annotations

import io
import zipfile

import pandas as pd
import streamlit as st

from dal_turing.forensics import profile_frame

st.set_page_config(page_title="DAL Forensic Workbench", layout="wide")
st.title("DAL Forensic Workbench")
st.caption("Local-only archive inspection. Test labels are never read or inferred.")

uploaded = st.file_uploader("Upload the official competition ZIP or a training CSV", type=["zip", "csv"])
if uploaded is None:
    st.info("Upload a competition archive to inspect its training tables.")
    st.stop()

frames = {}
if uploaded.name.lower().endswith(".zip"):
    try:
        with zipfile.ZipFile(io.BytesIO(uploaded.getvalue())) as archive:
            members = [m for m in archive.infolist() if not m.is_dir() and m.filename.lower().endswith(".csv")]
            for member in members:
                path = member.filename.replace("\\", "/").lower()
                if "/test/" in f"/{path}" or path.startswith("test/"):
                    continue
                if "/train/" not in f"/{path}" and not path.startswith("train/"):
                    continue
                try:
                    frames[member.filename] = pd.read_csv(archive.open(member))
                except Exception as exc:
                    st.warning(f"Skipped unreadable training CSV {member.filename}: {exc}")
    except zipfile.BadZipFile:
        st.error("The uploaded ZIP is invalid.")
        st.stop()
else:
    frames[uploaded.name] = pd.read_csv(uploaded)

if not frames:
    st.warning("No training CSV files were found. The app deliberately ignores test paths.")
    st.stop()

st.metric("Training tables loaded", len(frames))
selected = st.selectbox("Select table", list(frames))
frame = frames[selected]
left, middle, right = st.columns(3)
left.metric("Rows", f"{len(frame):,}")
middle.metric("Columns", len(frame.columns))
right.metric("Duplicate rows", int(frame.duplicated().sum()))
st.subheader("Schema and forensic profile")
profile = profile_frame(frame, table_id=selected)
st.dataframe(pd.DataFrame(profile["columns"]), use_container_width=True)
st.subheader("Candidate functional dependencies")
if profile["functional_dependency_candidates"]:
    st.dataframe(pd.DataFrame(profile["functional_dependency_candidates"]), use_container_width=True)
else:
    st.write("No candidate dependency detected by the conservative scan.")
st.caption(profile["warning"])
st.subheader("Preview")
st.dataframe(frame.head(30), use_container_width=True)
st.download_button("Download profile JSON", pd.Series(profile).to_json(indent=2), file_name="forensic_profile.json", mime="application/json")
