from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .io import draw_document_overlay, list_images_in_directory, read_image
from .pipeline import DocumentDetectionError, ProcessResult, process_document
from .preprocess import preprocess_for_detection


def compute_preview_scale(
    *,
    image_width: int,
    image_height: int,
    viewport_width: int,
    viewport_height: int,
    zoom_percent: float,
    fit_to_window: bool,
) -> float:
    if image_width <= 0 or image_height <= 0:
        return 1.0

    zoom_factor = max(0.1, min(5.0, float(zoom_percent) / 100.0))
    base_scale = 1.0

    if fit_to_window and viewport_width > 1 and viewport_height > 1:
        fit_scale_w = viewport_width / float(image_width)
        fit_scale_h = viewport_height / float(image_height)
        base_scale = min(fit_scale_w, fit_scale_h, 1.0)

    return max(0.05, min(5.0, base_scale * zoom_factor))


class DocscanApp:
    TAB_SPECS: tuple[tuple[str, str], ...] = (
        ("original", "Original"),
        ("corners", "Cantos"),
        ("selection", "Area de Recorte"),
        ("warped", "Perspectiva"),
        ("cropped", "Recorte Final"),
        ("thresholded", "Threshold Adaptativo"),
        ("otsu", "Otsu"),
        ("otsu_opened", "Otsu + Abertura"),
        ("edges", "Bordas"),
        ("final_mask", "Mascara Final"),
    )

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Docscan - Correcao de Documento")
        self.root.geometry("1520x980")

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.prefix_var = tk.StringVar()
        self.metrics_var = tk.BooleanVar(value=True)
        self.fit_to_window_var = tk.BooleanVar(value=True)
        self.preview_zoom_var = tk.DoubleVar(value=100.0)
        self.zoom_label_var = tk.StringVar(value="100%")
        self.status_var = tk.StringVar(value="Selecione uma imagem para iniciar.")

        self.asset_dir = Path(__file__).resolve().parents[2] / "asset_test"
        self.asset_listbox: tk.Listbox | None = None
        self._asset_images: list[Path] = []

        self._preview_tab_frames: dict[str, ttk.Frame] = {}
        self._preview_canvases: dict[str, tk.Canvas] = {}
        self._preview_canvas_items: dict[str, int] = {}
        self._preview_refs: dict[str, ImageTk.PhotoImage] = {}
        self._preview_sources: dict[str, np.ndarray] = {}

        self._build_layout()
        self._reload_asset_images()

    def _build_layout(self) -> None:
        controls = ttk.Frame(self.root, padding=12)
        controls.pack(fill=tk.X)

        ttk.Label(controls, text="Imagem de entrada").grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(controls, textvariable=self.input_var, width=80).grid(row=0, column=1, padx=8, sticky=tk.EW)
        ttk.Button(controls, text="Buscar", command=self._pick_input).grid(row=0, column=2, padx=4)

        ttk.Label(controls, text="Diretorio de saida").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Entry(controls, textvariable=self.output_var, width=80).grid(row=1, column=1, padx=8, sticky=tk.EW)
        ttk.Button(controls, text="Buscar", command=self._pick_output).grid(row=1, column=2, padx=4)

        ttk.Label(controls, text="Prefixo").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Entry(controls, textvariable=self.prefix_var, width=24).grid(row=2, column=1, sticky=tk.W, padx=8)

        options = ttk.Frame(controls)
        options.grid(row=3, column=1, sticky=tk.W, padx=8, pady=4)
        ttk.Checkbutton(options, text="Salvar metricas JSON", variable=self.metrics_var).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Checkbutton(
            options,
            text="Ajustar a janela",
            variable=self.fit_to_window_var,
            command=self._on_fit_mode_changed,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(options, text="Zoom").pack(side=tk.LEFT)
        zoom_scale = ttk.Scale(
            options,
            from_=50,
            to=250,
            orient=tk.HORIZONTAL,
            length=220,
            variable=self.preview_zoom_var,
            command=self._on_zoom_changed,
        )
        zoom_scale.pack(side=tk.LEFT, padx=6)
        ttk.Label(options, textvariable=self.zoom_label_var, width=6).pack(side=tk.LEFT)

        self.run_btn = ttk.Button(controls, text="Processar Documento", command=self._run)
        self.run_btn.grid(row=3, column=2, padx=4)
        controls.columnconfigure(1, weight=1)

        assets = ttk.LabelFrame(self.root, text="Imagens em asset_test", padding=8)
        assets.pack(fill=tk.X, padx=12, pady=(0, 8))

        list_wrap = ttk.Frame(assets)
        list_wrap.pack(fill=tk.X, expand=True)

        self.asset_listbox = tk.Listbox(list_wrap, height=6, exportselection=False)
        self.asset_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.asset_listbox.bind("<<ListboxSelect>>", self._on_asset_selected)

        scrollbar = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.asset_listbox.yview)
        scrollbar.pack(side=tk.LEFT, fill=tk.Y)
        self.asset_listbox.configure(yscrollcommand=scrollbar.set)

        actions = ttk.Frame(assets)
        actions.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(actions, text="Atualizar Lista", command=self._reload_asset_images).pack(side=tk.LEFT)
        ttk.Label(actions, text=f"Pasta: {self.asset_dir}").pack(side=tk.LEFT, padx=8)

        ttk.Label(self.root, textvariable=self.status_var, padding=12).pack(fill=tk.X)

        preview_container = ttk.Frame(self.root, padding=12)
        preview_container.pack(fill=tk.BOTH, expand=True)

        self.preview_tabs = ttk.Notebook(preview_container)
        self.preview_tabs.pack(fill=tk.BOTH, expand=True)

        for slot, title in self.TAB_SPECS:
            self._add_preview_tab(slot, title)

    def _add_preview_tab(self, slot: str, title: str) -> None:
        frame = ttk.Frame(self.preview_tabs)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        canvas = tk.Canvas(frame, background="#1f1f1f", highlightthickness=0)
        canvas.grid(row=0, column=0, sticky=tk.NSEW)

        y_scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
        y_scroll.grid(row=0, column=1, sticky=tk.NS)

        x_scroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=canvas.xview)
        x_scroll.grid(row=1, column=0, sticky=tk.EW)

        canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        canvas.configure(scrollregion=(0, 0, 0, 0))
        canvas.bind("<Configure>", lambda _event, s=slot: self._render_preview_slot(s))

        self.preview_tabs.add(frame, text=title)
        self._preview_tab_frames[slot] = frame
        self._preview_canvases[slot] = canvas

    def _pick_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Escolha uma imagem",
            filetypes=[
                ("Imagens", "*.jpg *.jpeg *.png *.heic *.heif *.bmp *.tiff"),
                ("Todos os arquivos", "*.*"),
            ],
        )
        if not path:
            return
        self._set_input(Path(path))

    def _pick_output(self) -> None:
        path = filedialog.askdirectory(title="Escolha diretorio de saida")
        if path:
            self.output_var.set(path)

    def _set_input(self, path: Path) -> None:
        self.input_var.set(str(path))
        if not self.output_var.get():
            self.output_var.set(str(path.parent / "out"))
        if not self.prefix_var.get():
            self.prefix_var.set(path.stem)

        self._clear_previews(keep_slots=("original",))
        self._show_preview_from_path("original", path)

    def _clear_previews(self, *, keep_slots: tuple[str, ...] = ()) -> None:
        for slot, canvas in self._preview_canvases.items():
            if slot in keep_slots:
                continue
            item_id = self._preview_canvas_items.pop(slot, None)
            if item_id is not None:
                canvas.delete(item_id)
            self._preview_refs.pop(slot, None)
            self._preview_sources.pop(slot, None)
            canvas.configure(scrollregion=(0, 0, 0, 0))

    def _reload_asset_images(self) -> None:
        if self.asset_listbox is None:
            return

        self._asset_images = list_images_in_directory(self.asset_dir)
        self.asset_listbox.delete(0, tk.END)

        for image_path in self._asset_images:
            self.asset_listbox.insert(tk.END, image_path.name)

        if self._asset_images:
            self.status_var.set(f"{len(self._asset_images)} imagem(ns) listada(s) em asset_test.")
        else:
            self.status_var.set(f"Nenhuma imagem encontrada em {self.asset_dir}.")

    def _on_asset_selected(self, _event: tk.Event | None = None) -> None:
        if self.asset_listbox is None:
            return

        selection = self.asset_listbox.curselection()
        if not selection:
            return

        image_path = self._asset_images[selection[0]]
        self._set_input(image_path)
        self.status_var.set(f"Selecionado: {image_path.name}")

    def _on_zoom_changed(self, _value: str | None = None) -> None:
        zoom = int(round(float(self.preview_zoom_var.get())))
        self.zoom_label_var.set(f"{zoom}%")
        for slot in list(self._preview_sources.keys()):
            self._render_preview_slot(slot)

    def _on_fit_mode_changed(self) -> None:
        for slot in list(self._preview_sources.keys()):
            self._render_preview_slot(slot)

    def _run(self) -> None:
        input_path = self.input_var.get().strip()
        output_dir = self.output_var.get().strip()
        if not input_path:
            messagebox.showerror("Erro", "Selecione uma imagem de entrada.")
            return
        if not output_dir:
            messagebox.showerror("Erro", "Selecione um diretorio de saida.")
            return

        self.run_btn.configure(state=tk.DISABLED)
        self.status_var.set("Processando...")
        self.root.update_idletasks()

        try:
            result = process_document(
                input_path=input_path,
                output_dir=output_dir,
                prefix=self.prefix_var.get().strip() or None,
                image_format="jpg",
                write_metrics_json=self.metrics_var.get(),
            )
        except DocumentDetectionError as exc:
            self.status_var.set("Falha de deteccao.")
            messagebox.showerror("Falha de deteccao", str(exc))
            return
        except Exception as exc:
            self.status_var.set("Falha de processamento.")
            messagebox.showerror("Erro", str(exc))
            return
        finally:
            self.run_btn.configure(state=tk.NORMAL)

        self._render_result(result)

    def _render_result(self, result: ProcessResult) -> None:
        self._show_preview_from_path("warped", result.warped_path)
        self._show_preview_from_path("cropped", result.cropped_path)

        input_path = Path(self.input_var.get().strip())
        try:
            original = read_image(input_path)
        except Exception:
            original = None

        if original is not None:
            self._set_preview("original", original)

            points_raw = result.metrics.get("detected_points", [])
            points = np.asarray(points_raw, dtype=np.float32)
            if points.shape == (4, 2):
                corners = draw_document_overlay(
                    original,
                    points,
                    confidence=float(result.metrics.get("confidence", 0.0)),
                )
                selection = self._draw_selection_overlay(original, points)
                self._set_preview("corners", corners)
                self._set_preview("selection", selection)

            artifacts = preprocess_for_detection(original)
            self._set_preview("thresholded", artifacts.thresholded)
            self._set_preview("otsu", artifacts.otsu)
            self._set_preview("otsu_opened", artifacts.otsu_opened)
            self._set_preview("edges", artifacts.edges)
            self._set_preview("final_mask", artifacts.closed)

        confidence = result.metrics.get("confidence", 0.0)
        elapsed = result.metrics.get("processing_ms", 0.0)
        detection_mask = result.metrics.get("detection_mask", "desconhecida")
        self.status_var.set(
            f"Sucesso. confianca={confidence:.2f}, mascara={detection_mask}, tempo={elapsed:.1f}ms"
        )

        corners_tab = self._preview_tab_frames.get("corners")
        if corners_tab is not None:
            self.preview_tabs.select(corners_tab)

    def _draw_selection_overlay(self, original: np.ndarray, points: np.ndarray) -> np.ndarray:
        overlay = original.copy()
        quad = np.asarray(points, dtype=np.int32).reshape(4, 2)

        tinted = overlay.copy()
        cv2.fillConvexPoly(tinted, quad, color=(0, 255, 255))
        cv2.addWeighted(tinted, 0.28, overlay, 0.72, 0.0, dst=overlay)
        cv2.polylines(overlay, [quad], isClosed=True, color=(0, 255, 0), thickness=4)

        for idx, (x, y) in enumerate(quad):
            cv2.circle(overlay, (int(x), int(y)), 9, (0, 128, 255), thickness=-1)
            cv2.putText(
                overlay,
                str(idx + 1),
                (int(x) + 10, int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return overlay

    def _show_preview_from_path(self, slot: str, path: Path) -> None:
        try:
            img = read_image(path)
        except Exception:
            return
        self._set_preview(slot, img)

    def _set_preview(self, slot: str, image: np.ndarray) -> None:
        if image.ndim == 2:
            bgr_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            bgr_image = image

        self._preview_sources[slot] = bgr_image
        self._render_preview_slot(slot)

    def _render_preview_slot(self, slot: str) -> None:
        source = self._preview_sources.get(slot)
        canvas = self._preview_canvases.get(slot)
        if source is None or canvas is None:
            return

        src_h, src_w = source.shape[:2]
        viewport_w = max(int(canvas.winfo_width()), 1)
        viewport_h = max(int(canvas.winfo_height()), 1)
        scale = compute_preview_scale(
            image_width=src_w,
            image_height=src_h,
            viewport_width=viewport_w,
            viewport_height=viewport_h,
            zoom_percent=float(self.preview_zoom_var.get()),
            fit_to_window=bool(self.fit_to_window_var.get()),
        )

        new_w = max(int(round(src_w * scale)), 1)
        new_h = max(int(round(src_h * scale)), 1)

        interpolation = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(source, (new_w, new_h), interpolation=interpolation)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tk_image = ImageTk.PhotoImage(pil_img)

        item_id = self._preview_canvas_items.get(slot)
        if item_id is None:
            item_id = canvas.create_image(0, 0, anchor=tk.NW, image=tk_image)
            self._preview_canvas_items[slot] = item_id
        else:
            canvas.itemconfigure(item_id, image=tk_image)

        offset_x = max((viewport_w - new_w) // 2, 0)
        offset_y = max((viewport_h - new_h) // 2, 0)
        canvas.coords(item_id, offset_x, offset_y)

        region_w = max(viewport_w, offset_x + new_w)
        region_h = max(viewport_h, offset_y + new_h)
        canvas.configure(scrollregion=(0, 0, region_w, region_h))
        self._preview_refs[slot] = tk_image


def main() -> int:
    root = tk.Tk()
    app = DocscanApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
