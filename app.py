import os
from pathlib import Path
import tempfile
import subprocess
import shutil

import pandas as pd
import plotly.express as px
import streamlit as st

from danceiq.pose_engine import extract_pose_video
from danceiq.comparison import compare_tracks, longest_track

st.set_page_config(
    page_title="DanceIQ | Dance Analysis",
    page_icon="💃",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1500px;}
    .hero {padding: 1.25rem 1.5rem; border-radius: 16px;
           background: linear-gradient(110deg, #282044, #47264f);
           margin-bottom: 1.2rem;}
    .hero h1 {margin: 0; color: white; font-size: 2.2rem;}
    .hero p {margin: .35rem 0 0 0; color: #e8dff2;}
    .video-panel {padding: .8rem; border: 1px solid rgba(128,128,128,.25);
                  border-radius: 14px; margin-bottom: .5rem;}
    .small-note {font-size: .85rem; opacity: .75;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>💃 DanceIQ</h1>
  <p>AI-powered pose tracking and choreography comparison</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Analysis settings")
    stride = st.select_slider("Process every Nth frame", options=[1, 2, 3, 4, 5], value=2)
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)
    max_frames = st.slider("Maximum sampled frames per video", 100, 800, 400, 50)
    st.divider()
    st.caption("Tip: use videos showing the same choreography, with the full body visible.")

st.subheader("1. Upload choreography videos")
left, right = st.columns(2, gap="large")
with left:
    ref = st.file_uploader("Reference video", type=["mp4", "mov", "avi", "mkv"], key="ref_upload")
with right:
    attempt = st.file_uploader("Performer video", type=["mp4", "mov", "avi", "mkv"], key="performer_upload")

def save_upload(uploaded_file):
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded_file.getbuffer())
        return f.name

def browser_compatible_mp4(source_path):
    """Transcode OpenCV mp4v output to H.264/yuv420p for browser playback."""
    destination = str(Path(source_path).with_name(Path(source_path).stem + "_h264.mp4"))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return source_path, False, "FFmpeg was not found; showing the original annotated MP4."

    command = [
        ffmpeg, "-y", "-i", source_path,
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", destination
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode == 0 and os.path.exists(destination) and os.path.getsize(destination) > 0:
        return destination, True, ""
    detail = completed.stderr[-1200:] if completed.stderr else "Unknown FFmpeg error."
    return source_path, False, "Video conversion did not complete. " + detail

def read_video_bytes(path):
    with open(path, "rb") as f:
        return f.read()

if ref and attempt:
    st.success(f"Both videos uploaded: **{ref.name}** and **{attempt.name}**")
else:
    st.info("Upload both the reference choreography and performer video to begin.")

analyse = st.button(
    "🚀 Analyse dance performance",
    type="primary",
    use_container_width=True,
    disabled=not (ref and attempt),
)

if analyse:
    temp_inputs = []
    try:
        with st.spinner("Preparing videos..."):
            rpath = save_upload(ref)
            ppath = save_upload(attempt)
            temp_inputs.extend([rpath, ppath])

            rout = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            pout = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

        st.subheader("2. Analysing pose sequences")
        progress_col1, progress_col2 = st.columns(2)
        ref_progress = progress_col1.progress(0, text="Reference video: waiting")
        performer_progress = progress_col2.progress(0, text="Performer video: waiting")

        with st.spinner("Loading YOLO pose model and tracking dancers..."):
            ref_tracks, ref_meta = extract_pose_video(
                rpath, rout, stride, conf, max_frames,
                lambda value: ref_progress.progress(value, text="Reference: extracting poses")
            )
            performer_tracks, performer_meta = extract_pose_video(
                ppath, pout, stride, conf, max_frames,
                lambda value: performer_progress.progress(value, text="Performer: extracting poses")
            )

            if not ref_tracks:
                raise RuntimeError("No reference dancer track was detected. Try a clearer full-body video or lower the detection confidence.")
            if not performer_tracks:
                raise RuntimeError("No performer track was detected. Try a clearer full-body video or lower the detection confidence.")

            ref_id, ref_sequence = longest_track(ref_tracks)
            performer_id, performer_sequence = longest_track(performer_tracks)
            analysis = compare_tracks(ref_sequence, performer_sequence)

        ref_browser, ref_converted, ref_message = browser_compatible_mp4(rout)
        performer_browser, performer_converted, performer_message = browser_compatible_mp4(pout)

        st.session_state["danceiq_result"] = {
            "analysis": analysis,
            "reference_video": ref_browser,
            "performer_video": performer_browser,
            "reference_meta": ref_meta,
            "performer_meta": performer_meta,
            "reference_id": ref_id,
            "performer_id": performer_id,
            "reference_name": ref.name,
            "performer_name": attempt.name,
            "reference_converted": ref_converted,
            "performer_converted": performer_converted,
            "video_messages": [m for m in [ref_message, performer_message] if m],
        }
        st.success("Dance analysis completed!")
    except Exception as error:
        st.error(f"Analysis failed: {error}")
    finally:
        for path in temp_inputs:
            try:
                os.remove(path)
            except OSError:
                pass

if "danceiq_result" in st.session_state:
    saved = st.session_state["danceiq_result"]
    result = saved["analysis"]
    st.divider()
    st.subheader("3. Performance overview")

    m1, m2, m3 = st.columns(3)
    m1.metric("Pose similarity", f'{result["overall_score"]}%')
    m2.metric("Reference tracked frames", saved["reference_meta"]["sampled_frames"])
    m3.metric("Performer tracked frames", saved["performer_meta"]["sampled_frames"])
    st.caption(
        f'Longest detected track IDs — Reference: {saved["reference_id"]} · '
        f'Performer: {saved["performer_id"]}'
    )

    st.subheader("4. Annotated videos")
    st.caption("These are the processed videos with detected people and pose keypoints drawn on the frames.")
    video_left, video_right = st.columns(2, gap="large")
    with video_left:
        st.markdown(f"**Reference — {saved['reference_name']}**")
        st.video(read_video_bytes(saved["reference_video"]), format="video/mp4")
        st.download_button(
            "⬇️ Download reference annotated video",
            data=read_video_bytes(saved["reference_video"]),
            file_name="danceiq_reference_annotated.mp4",
            mime="video/mp4",
            use_container_width=True,
        )
    with video_right:
        st.markdown(f"**Performer — {saved['performer_name']}**")
        st.video(read_video_bytes(saved["performer_video"]), format="video/mp4")
        st.download_button(
            "⬇️ Download performer annotated video",
            data=read_video_bytes(saved["performer_video"]),
            file_name="danceiq_performer_annotated.mp4",
            mime="video/mp4",
            use_container_width=True,
        )

    for message in saved["video_messages"]:
        st.warning(message)

    st.subheader("5. Joint-level differences")
    if result["joint_errors"]:
        df = pd.DataFrame([
            {"Joint": joint, "Mean normalized error": error}
            for joint, error in result["joint_errors"].items()
        ]).sort_values("Mean normalized error", ascending=True)
        chart = px.bar(
            df.sort_values("Mean normalized error", ascending=False),
            x="Mean normalized error",
            y="Joint",
            orientation="h",
            title="Pose difference by body joint",
        )
        chart.update_layout(height=430, yaxis_title="", xaxis_title="Mean normalized error")
        st.plotly_chart(chart, use_container_width=True)
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.info("No joint-level difference values were returned for this comparison.")

    st.subheader("6. Movement feedback")
    if result["feedback"]:
        for feedback_line in result["feedback"]:
            st.write("• " + feedback_line)
    else:
        st.write("No additional movement feedback was generated.")

    report = pd.DataFrame([
        {"Metric": "Pose similarity score (%)", "Value": result["overall_score"]},
        {"Metric": "Mean pose distance", "Value": result["mean_pose_distance"]},
        {"Metric": "Reference track ID", "Value": saved["reference_id"]},
        {"Metric": "Performer track ID", "Value": saved["performer_id"]},
        {"Metric": "Reference tracked frames", "Value": saved["reference_meta"]["sampled_frames"]},
        {"Metric": "Performer tracked frames", "Value": saved["performer_meta"]["sampled_frames"]},
    ])
    st.download_button(
        "📄 Download analysis report (CSV)",
        data=report.to_csv(index=False),
        file_name="danceiq_report.csv",
        mime="text/csv",
    )

st.divider()
st.caption("DanceIQ uses pose-similarity estimates for a prototype comparison. The score is not a certified professional dance grade.")
