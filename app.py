        "Folder proyek penelitian",
        value=DEFAULT_PROJECT_DIR,
        help=(
            "Folder lokal opsional untuk class_names.json dan file ringkasan. "
            "Checkpoint diunduh otomatis dari Google Drive."
        )
    )
    st.caption(f"Perangkat: {DEVICE}")

try:
    class_names = read_class_names(project_dir)

    if page == "Beranda":
        render_home()
    elif page == "Ringkasan Penelitian":
        render_research_summary(project_dir)
    else:
        render_prediction_demo(project_dir, class_names)

except Exception as error:
    st.error("Aplikasi belum dapat membaca berkas proyek penelitian.")
    st.code(str(error))
    st.markdown(
        """
        **Pastikan folder checkpoint Google Drive memiliki struktur berikut:**
        ```text
        checkpoints/
        ├── model0_noaug.pt
        ├── Model-Rotation/best.pt
        ├── Model-Flip/best.pt
        ├── Model-Translation/best.pt
        ├── Model-Shear/best.pt
        ├── Model-Scale/best.pt
        ├── Model-Brightness/best.pt
        └── Model-Contrast/best.pt
        ```
        Folder harus dapat diakses dengan izin **Anyone with the link – Viewer**.
        """
    )