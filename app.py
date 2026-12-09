import streamlit as st
import os
import pandas as pd
import re
import shutil
from pathlib import Path
from video_utils import extract_metadata, batch_extract_metadata, infer_video_type, evaluate_qc, flatten_directory, has_audio_track, sort_into_category_folders

def extract_style_id(filename):
    match = re.search(r'\d+', filename)
    if match:
        return match.group(0)
    return filename

# Configure Streamlit page
st.set_page_config(layout="wide", page_title="Maxi Ai")

# --- Custom CSS Styling ---
st.markdown("""
<style>
    /* Custom Header */
    .custom-header-container {
        background-color: #1E3A8A;
        padding: 20px;
        border-radius: 8px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
    }
    .custom-header-container h1 {
        color: white !important;
        margin: 0;
        padding: 0;
    }

    /* Windows Properties Box */
    .win-prop-card {
        background-color: #FFFFFF;
        border: 2px solid #3B82F6;
        border-radius: 6px;
        padding: 15px;
        font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
        color: #333333;
        box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
        margin-top: 15px;
    }
    .win-prop-header {
        font-size: 1.1em;
        font-weight: 600;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 10px;
        margin-bottom: 10px;
        color: #1F2937;
    }
    .win-prop-row {
        display: flex;
        margin-bottom: 8px;
        font-size: 0.9em;
    }
    .win-prop-label {
        width: 120px;
        color: #6B7280;
        font-weight: 500;
    }
    .win-prop-val {
        flex: 1;
        color: #111827;
    }

    /* QC Badges */
    .qc-pass-box {
        background-color: #DCFCE7;
        color: #166534;
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #BBF7D0;
    }
    .qc-fail-box {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #FECACA;
    }

    /* Previous/Next Video Button Styles */
    .prev-btn {
        background-color: #FF4D4D !important;
        color: white !important;
        font-weight: bold;
        border: none !important;
        padding: 8px 12px;
        border-radius: 6px;
        width: 100%;
        margin-top: 10px;
    }
    .next-btn {
        background-color: #28a745 !important;
        color: white !important;
        font-weight: bold;
        border: none !important;
        padding: 8px 12px;
        border-radius: 6px;
        width: 100%;
        margin-top: 10px;
    }

    /* Navigation button overrides - target buttons by key */
    button[key="prev_button"] {
        background-color: #FF4D4D !important;
        color: white !important;
        font-weight: bold !important;
        border: none !important;
        height: 45px !important;
        width: 100% !important;
    }
    button[key="prev_button"] p {
        color: white !important;
        font-weight: bold !important;
        margin: 0 !important;
    }
    button[key="next_button"] {
        background-color: #28a745 !important;
        color: white !important;
        font-weight: bold !important;
        border: none !important;
        height: 45px !important;
        width: 100% !important;
    }
    button[key="next_button"] p {
        color: white !important;
        font-weight: bold !important;
        margin: 0 !important;
    }

    /* Primary Button Base (Color) */
    button[kind="primary"] {
        background: linear-gradient(45deg, #FF3F6C, #FF7E5F) !important;
        color: white !important;
        border: none !important;
        font-weight: bold !important;
    }

    /* Apply animation ONLY to the Enter button in the 2nd column */
    div[data-testid="column"]:nth-child(2) button[kind="primary"] {
        animation: pulse 2s infinite !important;
    }

    @keyframes pulse {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 63, 108, 0.7); }
        50% { transform: scale(1.05); box-shadow: 0 0 0 10px rgba(255, 63, 108, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 63, 108, 0); }
    }

    /* Make text copyable with double click */
    /* Removed per user request to restore normal drag selection */

    /* Red "🚨 Yes" badge styling in Has Audio column */
    .stDataFrame [data-testid="stText"] span[title="🚨 Yes"] {
        color: #DC2626 !important;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialize Session State ---
if 'selected_video_path' not in st.session_state:
    st.session_state.selected_video_path = None
if 'video_data' not in st.session_state:
    st.session_state.video_data = []
if 'raw_metadata' not in st.session_state:
    st.session_state.raw_metadata = {}
if 'refresh_trigger' not in st.session_state:
    st.session_state.refresh_trigger = 0
if 'current_idx' not in st.session_state:
    st.session_state.current_idx = None
if 'last_selected_rows' not in st.session_state:
    st.session_state.last_selected_rows = []
if 'selected_for_delete' not in st.session_state:
    st.session_state.selected_for_delete = set()
if 'filter_type' not in st.session_state:
    st.session_state.filter_type = "All"
if 'filter_format' not in st.session_state:
    st.session_state.filter_format = "All"
if 'filter_audio' not in st.session_state:
    st.session_state.filter_audio = "All"
if 'filter_filename' not in st.session_state:
    st.session_state.filter_filename = ""
if 'filter_video_type' not in st.session_state:
    st.session_state.filter_video_type = "All"

@st.cache_data(ttl=3600, show_spinner="Loading video metadata...")
def load_video_data(directory_path):
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
    data = []
    raw_meta_dict = {}

    if not directory_path or not os.path.exists(directory_path) or not os.path.isdir(directory_path):
        return data, raw_meta_dict

    file_paths = []
    for root, dirs, files in os.walk(directory_path):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext in video_extensions:
                file_path = os.path.join(root, filename)
                file_paths.append(file_path)

    # Create a single progress bar and text container before the loop starts
    progress_bar = st.empty()
    status_text = st.empty()

    # Process in batches of 100
    batch_size = 100
    for i in range(0, len(file_paths), batch_size):
        batch = file_paths[i:i+batch_size]
        batch_results = batch_extract_metadata(batch)

        for metadata in batch_results:
            if not metadata:
                continue

            file_path = os.path.join(directory_path, metadata["File name"])
            inferred_type = infer_video_type(metadata['_raw'])
            file_name_no_ext = os.path.splitext(metadata["File name"])[0]
            corrected_name = extract_style_id(file_name_no_ext)
            is_incorrect = file_name_no_ext != corrected_name

            # Compute has_audio once
            has_audio = has_audio_track(file_path)
            w = metadata['_raw']['width']
            h = metadata['_raw']['height']
            # Ensure duration is parsed as a numeric float for reliable comparison
            d = float(metadata['_raw']['duration'])
            flag_condition = (d < 10) and has_audio
            has_audio_text = "🚨 Yes" if flag_condition else ""
            # Store numeric duration for accurate filtering later
            metadata['_raw']['duration'] = d

            row = {
                "File name": file_name_no_ext,
                "Duration": metadata["Duration"],
                "Dimension": metadata["Dimension"],
                "Size": metadata["Size"],
                "Ratio": metadata["Ratio"],
                "Format": metadata['_raw']['extension'].upper(),
                "Type of video": inferred_type,
                "Has Audio": has_audio_text,
                "File path": file_path,
                "Corrected Name": corrected_name,
                "Is Incorrect": is_incorrect,
                "_duration_numeric": d,
                "_has_audio_bool": has_audio,
                "_flag_condition": flag_condition,
            }
            data.append(row)
            raw_meta_dict[file_path] = metadata['_raw']

            # Update UI progress
            progress_bar.progress(min(len(data) / len(file_paths), 1.0))
            status_text.text(f"Processing video {len(data)}/{len(file_paths)}")

    return data, raw_meta_dict

def format_duration_mmss(seconds):
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

# --- Header Section ---
st.markdown('<div class="custom-header-container"><h1>Welcome to Maxi Dashboard</h1></div>', unsafe_allow_html=True)

col_input, col_enter, col_sep, col_sort = st.columns([3, 1, 1.2, 1.2])
with col_input:
    st.markdown('<p style="color: #FF3F6C; font-weight: bold; margin-bottom: 5px;">Put your URL 👇</p>', unsafe_allow_html=True)
    url_input = st.text_input("URL Input", value="", label_visibility="collapsed")
with col_enter:
    st.write("&nbsp;") # Spacer
    st.write("&nbsp;") # Spacer
    if st.button("Enter", type="primary", use_container_width=True):
        st.session_state.refresh_trigger += 1
with col_sep:
    st.write("&nbsp;") # Spacer
    st.write("&nbsp;") # Spacer
    if st.button("Separate in folder", type="primary", use_container_width=True):
        copied_count = flatten_directory(url_input)
        st.success(f"Successfully copied/cloned {copied_count} videos")
        st.session_state.refresh_trigger += 1 # Trigger a rerun
        st.rerun()
with col_sort:
    st.write("&nbsp;") # Spacer
    st.write("&nbsp;") # Spacer
    if st.button("📁 Sort by Category", use_container_width=True):
        if url_input and os.path.isdir(url_input):
            # Load data first to get types
            temp_data, _ = load_video_data(url_input)
            if temp_data:
                counts = sort_into_category_folders(temp_data, url_input)
                msg_parts = []
                if counts['Catalog'] > 0:
                    msg_parts.append(f"📹 Catalog: {counts['Catalog']}")
                if counts['List_View'] > 0:
                    msg_parts.append(f"📋 List View: {counts['List_View']}")
                if counts['Brand_Video'] > 0:
                    msg_parts.append(f"🎬 Brand Video: {counts['Brand_Video']}")
                if counts['Uncategorized'] > 0:
                    msg_parts.append(f"❓ Uncategorized: {counts['Uncategorized']}")
                st.success(f"Videos sorted into category folders! {' | '.join(msg_parts)}")
                st.session_state.refresh_trigger += 1
                st.rerun()
            else:
                st.warning("No videos found to sort.")
        else:
            st.warning("Please enter a valid directory path first.")

# --- Load Data based on URL ---
_ = st.session_state.refresh_trigger 
video_data, raw_metadata = load_video_data(url_input)
st.session_state.video_data = video_data
st.session_state.raw_metadata = raw_metadata

# --- Main Layout: 3 Columns ---
col1, col2, col3 = st.columns([1.5, 1, 1], gap="medium")

# --- Panel 1: Left Panel (Table & Batch Actions) ---
with col1:
    folder_name = os.path.basename(url_input) if url_input else "Unknown Folder"
    video_count = len(video_data)

    if st.session_state.current_idx is not None and video_count > 0:
        current_video_num = st.session_state.current_idx + 1
        videos_left = max(0, video_count - current_video_num)
        st.subheader(f"📁 {folder_name} (No. {current_video_num} playing, {videos_left} remaining)")
    else:
        st.subheader(f"📁 {folder_name} ({video_count} videos)")

    if video_data:
        df = pd.DataFrame(video_data)

        # ── Quick Filter Buttons by Type of Video ────────────────────────────
        all_types = sorted(df['Type of video'].dropna().unique().tolist())
        type_counts = df['Type of video'].value_counts().to_dict()

        st.markdown("**🎬 Filter by Type of Video:**")
        # Build button labels with counts
        filter_labels = ["All"] + all_types
        filter_cols = st.columns(len(filter_labels))
        for i, label in enumerate(filter_labels):
            with filter_cols[i]:
                count = len(df) if label == "All" else type_counts.get(label, 0)
                is_active = st.session_state.filter_video_type == label
                btn_label = f"{'✅ ' if is_active else ''}{label} ({count})"
                if st.button(btn_label, key=f"ftype_{i}", use_container_width=True):
                    st.session_state.filter_video_type = label
                    st.rerun()

        # Apply type filter
        if st.session_state.filter_video_type != "All":
            display_df = df[df['Type of video'] == st.session_state.filter_video_type].reset_index(drop=True)
        else:
            display_df = df.copy()

        # ── Build display dataframe with Select column ──────────────────────
        display_cols = ["Select", "File name", "Duration", "Dimension", "Size",
                        "Ratio", "Format", "Type of video", "Has Audio", "▶ Play Video", "🛠️ Fix"]

        display_df['Select'] = display_df['File path'].apply(lambda p: p in st.session_state.selected_for_delete)
        display_df['▶ Play Video'] = "▶ Play"
        display_df['🛠️ Fix'] = display_df['Is Incorrect'].apply(lambda x: "🛠️ Fix Name" if x else None)

        # ── Warning banners ─────────────────────────────────────────────────
        st.info("💡 Tip: Select rows using the ✔ Select column, then use the action buttons below the table.")

        # Flag videos with duration < 10s AND has_audio == True
        # Use the stored numeric duration and boolean flags for accurate filtering
        audio_flagged = df[(df['_duration_numeric'] < 10) & (df['_has_audio_bool'] == True)]
        if len(audio_flagged) > 0:
            flagged_names = ", ".join(audio_flagged['File name'].astype(str).tolist())
            st.error(f"🚨 **AUDIO DETECTED IN {len(audio_flagged)} VIDEO(S) UNDER 10 SECONDS!** Affected: **{flagged_names}**")

        incorrect_files = df[df['Is Incorrect'] == True]
        if len(incorrect_files) > 0:
            col_warn, col_fix = st.columns([3, 1])
            with col_warn:
                st.warning(f"⚠️ Detected {len(incorrect_files)} video(s) with extra characters in filename.")
            with col_fix:
                if st.button("Fix All Incorrect Names", type="primary", use_container_width=True):
                    success_count = 0
                    for _, row_data in incorrect_files.iterrows():
                        old_filepath = row_data['File path']
                        corrected_name = row_data['Corrected Name']
                        ext = os.path.splitext(old_filepath)[1]
                        target_dir = os.path.join(os.path.dirname(old_filepath), "Auto_Renamed_Videos")
                        os.makedirs(target_dir, exist_ok=True)
                        new_filepath = os.path.join(target_dir, f"{corrected_name}{ext}")
                        try:
                            shutil.copy2(old_filepath, new_filepath)
                            success_count += 1
                        except Exception as e:
                            st.error(f"Failed to copy {old_filepath}: {e}")
                    if success_count > 0:
                        st.success(f"Auto-corrected {success_count} files into 'Auto_Renamed_Videos'!")
                        st.session_state.refresh_trigger += 1
                        st.rerun()

        # ── Play / Fix callbacks ─────────────────────────────────────────────
        def handle_play():
            click = st.session_state.get("play_video_click")
            if click:
                fpath = display_df.iloc[click['row']]['File path']
                for i, v in enumerate(video_data):
                    if v['File path'] == fpath:
                        st.session_state.current_idx = i
                        break

        def handle_fix():
            click = st.session_state.get("fix_video_click")
            if click:
                row_data = display_df.iloc[click['row']]
                old_filepath = row_data['File path']
                corrected_name = row_data['Corrected Name']
                ext = os.path.splitext(old_filepath)[1]
                target_dir = os.path.join(os.path.dirname(old_filepath), "Auto_Renamed_Videos")
                os.makedirs(target_dir, exist_ok=True)
                new_filepath = os.path.join(target_dir, f"{corrected_name}{ext}")
                try:
                    shutil.copy2(old_filepath, new_filepath)
                    st.toast(f"Copied as {corrected_name}{ext}")
                    st.session_state.refresh_trigger += 1
                except Exception as e:
                    st.error(f"Failed to copy file: {e}")
                    
# ── Format File name with red badge for active video ──────────────────
        if video_data and st.session_state.get('current_idx') is not None:
            active_name = video_data[st.session_state.current_idx]['File name']
            # Adds a red marker right in the table cell
            display_df['File name'] = display_df['File name'].apply(
                lambda x: f"🔴 {x}" if str(x) == str(active_name) else str(x)
            )

        # ── Active Video Indicator Banner ──────────────────────────────────
        if video_data and st.session_state.get('current_idx') is not None:
            active_v = video_data[st.session_state.current_idx]
            st.markdown(
                f"🎬 **Currently Playing:** <span style='color:red; font-weight:bold; background-color:#ffe6e6; padding:3px 8px; border-radius:4px;'>{active_v['File name']}</span>", 
                unsafe_allow_html=True
            )

        # ── Editable Table ────────────────────────────────────────────────
        edited = st.data_editor(
            display_df[display_cols],
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            column_config={
                "Select": st.column_config.CheckboxColumn(
                    "✔ Select",
                    help="Tick to mark for deletion",
                    default=False,
                    width=28,
                ),
                "File name": st.column_config.TextColumn("File name", width=80),
                "Duration": st.column_config.TextColumn("Duration", width=60),
                "Dimension": st.column_config.TextColumn("Dimension", width=80),
                "Size": st.column_config.TextColumn("Size", width=60),
                "Ratio": st.column_config.TextColumn("Ratio", width=45),
                "Format": st.column_config.TextColumn("Format", width=50),
                "Type of video": st.column_config.TextColumn("Type of video", width=75),
                "Has Audio": st.column_config.TextColumn("Has Audio", width=55),
                "▶ Play Video": st.column_config.ButtonColumn(
                    "▶ Play Video",
                    help="Click to play",
                    on_click=handle_play,
                    key="play_video_click",
                    width="small",
                ),
                "🛠️ Fix": st.column_config.ButtonColumn(
                    "🛠️ Fix",
                    help="Copy with corrected filename",
                    on_click=handle_fix,
                    key="fix_video_click",
                    width="small",
                ),
            },
            disabled=["File name", "Duration", "Dimension", "Size", "Ratio",
                       "Format", "Type of video", "Has Audio", "▶ Play Video", "🛠️ Fix"],
        )

        # Sync selections from the edited table back to session state
        if edited is not None:
            for i, row in edited.iterrows():
                fpath = display_df.iloc[i]['File path']
                if row['Select']:
                    st.session_state.selected_for_delete.add(fpath)
                else:
                    st.session_state.selected_for_delete.discard(fpath)

        # ── Action strip below table ─────────────────────────────────────────
        num_sel = len(st.session_state.selected_for_delete)
        a1, a1b, a2, a3, a4 = st.columns([1.1, 1.1, 0.9, 0.9, 1.4])
        with a1:
            if st.button(f"☑ Select All ({len(display_df)})", use_container_width=True):
                st.session_state.selected_for_delete = set(display_df['File path'].tolist())
                st.rerun()
        with a1b:
            if st.button("☐ Deselect All", use_container_width=True):
                st.session_state.selected_for_delete = set()
                st.rerun()
        with a2:
            if st.button(f"🗑️ Delete ({num_sel})", type="primary",
                         use_container_width=True, disabled=(num_sel == 0)):
                deleted, errors = 0, []
                for fpath in list(st.session_state.selected_for_delete):
                    try:
                        if os.path.exists(fpath):
                            os.remove(fpath)
                            deleted += 1
                    except Exception as e:
                        errors.append(str(e))
                st.session_state.selected_for_delete = set()
                st.session_state.refresh_trigger += 1
                if deleted:
                    st.success(f"✅ Deleted {deleted} video(s).")
                if errors:
                    st.error("; ".join(errors))
                st.rerun()
        with a3:
            if st.button("📋 Copy All", use_container_width=True):
                cols_for_copy = ["File name", "Duration", "Dimension", "Size",
                                 "Ratio", "Format", "Type of video", "Has Audio"]
                copy_text = df[cols_for_copy].to_csv(sep="\t", index=False)
                try:
                    import pyperclip
                    pyperclip.copy(copy_text)
                    st.success(f"📋 Copied {len(df)} rows to clipboard!")
                except Exception:
                    st.code(copy_text, language="text")
                    st.info("Click the copy icon in the code block above.")
        with a4:
            if st.button("📋 Copy Style IDs", use_container_width=True):
                try:
                    df['File name'].to_clipboard(index=False, header=False)
                    st.success(f"Copied {len(df)} style IDs!")
                except Exception:
                    names_str = "\n".join(df['File name'].astype(str).tolist())
                    st.code(names_str, language="text")
                    st.info("Click the copy icon in the code block above.")

        st.markdown("---")
        # Batch rename feature
        rename_input = st.text_input("Rename video file (comma-separated list)")
        if st.button("Rename"):
            if rename_input:
                new_names = [n.strip() for n in rename_input.split(',')]
                if len(new_names) <= len(video_data):
                    for i, new_name in enumerate(new_names):
                        old_filepath = df.iloc[i]['File path']
                        old_dir = os.path.dirname(old_filepath)
                        ext = os.path.splitext(old_filepath)[1]
                        new_filename = f"{new_name}{ext}" if not new_name.endswith(ext) else new_name
                        new_filepath = os.path.join(old_dir, new_filename)
                        try:
                            os.rename(old_filepath, new_filepath)
                        except Exception as e:
                            st.error(f"Failed to rename {old_filepath}: {e}")
                    st.success("Renamed files successfully.")
                    st.session_state.refresh_trigger += 1
                    st.rerun()
                else:
                    st.error("Too many names provided for the number of videos.")
            else:
                st.warning("Please provide a comma-separated list of new names.")
                

    else:
        st.info("No videos found in the specified directory.")

# --- Panel 2: Middle Panel (Video Player & Windows Properties) ---
with col2:
    st.markdown('<h3 style="color: #2c3e50; font-family: \'Segoe UI\', Tahoma, Geneva, Verdana, sans-serif; font-weight: 600; letter-spacing: 0.5px; border-bottom: 2px solid #3B82F6; padding-bottom: 8px; margin-bottom: 15px;">Maxi Player</h3>', unsafe_allow_html=True)
    
    if st.session_state.current_idx is not None and st.session_state.current_idx < len(video_data):
        selected_filepath = video_data[st.session_state.current_idx]['File path']
        
        if os.path.exists(selected_filepath):
            # Render Video Player
            st.video(selected_filepath)
            
            # Next / Prev Buttons
            st.markdown("<br>", unsafe_allow_html=True)
            col_prev, col_next = st.columns(2)
            with col_prev:
                st.markdown('<div class="prev-btn">', unsafe_allow_html=True)
                if st.button("⬅ Previous Video", use_container_width=True, key="prev_button"):
                    if st.session_state.current_idx > 0:
                        st.session_state.current_idx -= 1
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
            with col_next:
                st.markdown('<div class="next-btn">', unsafe_allow_html=True)
                if st.button("Next Video ➡", use_container_width=True, key="next_button"):
                    if st.session_state.current_idx < len(video_data) - 1:
                        st.session_state.current_idx += 1
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
            

    else:
        st.write("Select a video from the table to preview.")

# --- Panel 3: Right Panel (QC Status) ---
with col3:
    st.subheader("Showing our uploading video will pass or not nad what is the issue in the video")
    
    if st.session_state.current_idx is not None and st.session_state.current_idx < len(video_data):
        selected_filepath = video_data[st.session_state.current_idx]['File path']
        
        if selected_filepath in raw_metadata:
            raw_meta = raw_metadata[selected_filepath]
            
            # Render Windows Properties Box
            selected_filename = os.path.basename(selected_filepath)
            filename_no_ext = os.path.splitext(selected_filename)[0]
            
            length_str = format_duration_mmss(raw_meta['duration'])
            res_str = f"{raw_meta['width']} x {raw_meta['height']}"
            fps_str = f"{raw_meta['fps']:.2f} fps" if raw_meta['fps'] > 0 else "Unknown"
            
            prop_html = f"""
            <div class="win-prop-card" style="margin-top: 0; margin-bottom: 20px;">
                <div class="win-prop-header">Properties</div>
                <div class="win-prop-row"><div class="win-prop-label">Style ID</div><div class="win-prop-val" style="font-weight: bold; color: #1D4ED8;">{filename_no_ext}</div></div>
                <div class="win-prop-row"><div class="win-prop-label">Length</div><div class="win-prop-val">{length_str}</div></div>
                <div class="win-prop-row"><div class="win-prop-label">Resolution</div><div class="win-prop-val">{res_str}</div></div>
                <div class="win-prop-row"><div class="win-prop-label">Frame rate</div><div class="win-prop-val">{fps_str}</div></div>
                <div class="win-prop-row"><div class="win-prop-label">Item type</div><div class="win-prop-val">{raw_meta['extension']}</div></div>
                <div class="win-prop-row"><div class="win-prop-label">File location</div><div class="win-prop-val">{selected_filepath}</div></div>
            </div>
            """
            st.markdown(prop_html, unsafe_allow_html=True)
            
            # Add Open Myntra button with custom styling and logo
            myntra_logo_url = "https://upload.wikimedia.org/wikipedia/commons/b/bc/Myntra_Logo.png"
            myntra_link = f"https://www.myntra.com/{filename_no_ext}"
            btn_html = f'''
            <a href="{myntra_link}" target="_blank" style="
                display: inline-flex;
                align-items: center;
                justify-content: center;
                background: linear-gradient(90deg, #ff3f6c 0%, #ff527b 100%);
                color: white;
                font-weight: bold;
                text-decoration: none;
                padding: 10px 20px;
                border-radius: 8px;
                font-size: 16px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
            ">
                <img src="{myntra_logo_url}" alt="Myntra Logo" style="height: 18px; margin-right: 8px;">
                Open Myntra Page
            </a>
            '''
            st.markdown(btn_html, unsafe_allow_html=True)
            
            # Find the inferred type from the dataframe
            inferred_type = "Unknown"
            if video_data:
                for row in video_data:
                    if row["File path"] == selected_filepath:
                        inferred_type = row["Type of video"]
                        break
            
            status, reasons = evaluate_qc(raw_meta, inferred_type, file_path=selected_filepath)
            
            if status == "PASS":
                html = f"""
                <div class="qc-pass-box">
                    <h2 style="margin-top:0;">PASS ✅</h2>
                    <p>This video meets all criteria for a <strong>{inferred_type}</strong>.</p>
                </div>
                """
                st.markdown(html, unsafe_allow_html=True)
            else:
                reasons_html = "".join([f"<li>{r}</li>" for r in reasons])
                html = f"""
                <div class="qc-fail-box">
                    <h2 style="margin-top:0; color:#991B1B;">FAIL ❌</h2>
                    <p><strong>Rejection Reasons:</strong></p>
                    <ul>{reasons_html}</ul>
                </div>
                """
                st.markdown(html, unsafe_allow_html=True)
            
    else:
        st.write("Select a video to see QC status.")
