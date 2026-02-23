import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

from load_dataset_module import LoadDatasetModule
from similarity_module import SimilarityEngine, SimilarityError


class RecommendationUI:

    def __init__(self, root, loader: LoadDatasetModule, engine: SimilarityEngine):
        self.root = root
        self.loader = loader
        self.engine = engine

        root.title("Music Recommendation System")
        root.configure(bg="#f5f5f5")

        self.build()

    def build(self):
    
        frm = ttk.Frame(self.root, padding=20)
        frm.grid(padx=20, pady=20)

     
        title = ttk.Label(
            frm,
            text="Music Recommendation System",
            font=("Segoe UI", 14, "bold")
        )
        title.grid(row=0, column=0, columnspan=2, pady=(0, 15))

    
        ttk.Label(frm, text="Similarity Metric:", font=("Segoe UI", 10, "bold")).grid(row=1, column=0, sticky="w")
        self.metric = tk.StringVar(value="cosine")
        metric_box = ttk.Combobox(
            frm,
            textvariable=self.metric,
            values=list(self.engine.metrics.keys()),
            state="readonly",
            width=25
        )
        metric_box.grid(row=1, column=1, sticky="w", pady=3)

      
        ttk.Label(frm, text="Compare by:", font=("Segoe UI", 10, "bold")).grid(row=2, column=0, sticky="w", pady=(10, 2))
        self.id_type = tk.StringVar(value="artist")

        ttk.Radiobutton(frm, text="Artist", variable=self.id_type, value="artist").grid(row=2, column=1, sticky="w")
        ttk.Radiobutton(frm, text="Track Name (artist/track)", variable=self.id_type, value="track_name").grid(row=3, column=1, sticky="w")
        ttk.Radiobutton(frm, text="Track ID", variable=self.id_type, value="track_id").grid(row=4, column=1, sticky="w")

      
        ttk.Label(frm, text="Recommendation 1:", font=("Segoe UI", 10, "bold")).grid(row=5, column=0, sticky="w", pady=(10, 0))
        self.entry1 = ttk.Entry(frm, width=50)
        self.entry1.grid(row=5, column=1, pady=2, sticky="w")

        ttk.Label(frm, text="Recommendation 2:", font=("Segoe UI", 10, "bold")).grid(row=6, column=0, sticky="w")
        self.entry2 = ttk.Entry(frm, width=50)
        self.entry2.grid(row=6, column=1, pady=2, sticky="w")

 
        button_style = {"width": 20}

        ttk.Button(frm, text="Compute Similarity", command=self.compute, **button_style)\
            .grid(row=7, column=0, pady=10, sticky="w")

        ttk.Button(frm, text="Quit", command=self.root.quit, **button_style)\
            .grid(row=7, column=1, pady=10, sticky="e")

      
        self.result = ttk.Label(frm, text="", font=("Segoe UI", 10, "bold"), foreground="#1a73e8")
        self.result.grid(row=8, column=0, columnspan=2, pady=(5, 10))

      
        ttk.Label(frm, text="Top 5 recommendations for Recommendation 1:", font=("Segoe UI", 10, "bold"))\
            .grid(row=9, column=0, columnspan=2, sticky="w")
        self.rec1 = scrolledtext.ScrolledText(frm, width=60, height=8, font=("Consolas", 9))
        self.rec1.grid(row=10, column=0, columnspan=2, pady=5)

        ttk.Label(frm, text="Top 5 recommendations for Recommendation 2:", font=("Segoe UI", 10, "bold"))\
            .grid(row=11, column=0, columnspan=2, sticky="w")
        self.rec2 = scrolledtext.ScrolledText(frm, width=60, height=8, font=("Consolas", 9))
        self.rec2.grid(row=12, column=0, columnspan=2, pady=5)

    def compute(self):
        id_type = self.id_type.get()
        metric = self.metric.get()
        a = self.entry1.get().strip()
        b = self.entry2.get().strip()

        if not a or not b:
            messagebox.showerror("Missing Input", "Both inputs must be provided.")
            return

        try:
            sim = self.engine.similarity_between(id_type, a, b, metric)
            self.result.config(text=f"Similarity = {sim:.4f}")
            self.show_recs(id_type, a, b, metric)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def show_recs(self, id_type, a, b, metric):
        self.rec1.delete("1.0", tk.END)
        self.rec2.delete("1.0", tk.END)

        try:
            if id_type == "artist":
                r1 = self.engine.top_k_similar_artists(a, metric=metric)
                r2 = self.engine.top_k_similar_artists(b, metric=metric)

                for name, score in r1:
                    self.rec1.insert(tk.END, f"{name:<30}  {score:.4f}\n")

                for name, score in r2:
                    self.rec2.insert(tk.END, f"{name:<30}  {score:.4f}\n")

            else:
                r1 = self.engine.top_k_similar_tracks(a, metric=metric)
                r2 = self.engine.top_k_similar_tracks(b, metric=metric)

                for art, tname, score in r1:
                    self.rec1.insert(tk.END, f"{art:<20}  {tname:<30}  {score:.4f}\n")

                for art, tname, score in r2:
                    self.rec2.insert(tk.END, f"{art:<20}  {tname:<30}  {score:.4f}\n")

        except Exception as e:
            messagebox.showwarning("Recommendation Error", str(e))
