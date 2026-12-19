import tkinter as tk
from PIL import Image, ImageDraw
import torch
from torchvision import transforms

from model import NeuralNetwork

SIZE, R = 280, 10
BG, FG, ACCENT, CARD = "#0f172a", "#f8fafc", "#38bdf8", "#1e293b"


class App:
    def __init__(self, root: tk.Tk) -> None:
        root.title("MNIST Studio")
        root.configure(bg=BG)

        self.device = torch.device("cpu")
        self.model = NeuralNetwork()
        self.model.load_state_dict(torch.load("mnist.pth", map_location=self.device))
        self.model.eval()

        self.tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        self.reset_img()

        wrap = tk.Frame(root, bg=BG, padx=16, pady=16)
        wrap.pack()

        left = tk.Frame(wrap, bg=BG)
        left.pack(side="left", padx=(0, 16))

        self.canvas = tk.Canvas(left, width=SIZE, height=SIZE, bg="#000", highlightthickness=2, highlightbackground="#334155")
        self.canvas.pack()
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_pos)

        tk.Button(
            left, text="Очистить", command=self.clear,
            bg=CARD, fg=FG, relief="flat", padx=14, pady=8, font=("Segoe UI", 10, "bold")
        ).pack(fill="x", pady=(10, 0))

        right = tk.Frame(wrap, bg=CARD, padx=14, pady=14)
        right.pack(side="left", fill="y")

        self.hero = tk.Label(right, text="—", bg=CARD, fg=ACCENT, font=("Segoe UI", 36, "bold"))
        self.hero.pack()
        self.conf = tk.Label(right, text="Нарисуй цифру", bg=CARD, fg="#94a3b8", font=("Segoe UI", 10))
        self.conf.pack(pady=(0, 10))

        self.bars, self.pcts = [], []
        for d in range(10):
            row = tk.Frame(right, bg=CARD)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=str(d), width=2, bg=CARD, fg=FG, font=("Consolas", 10, "bold")).pack(side="left")
            bar = tk.Canvas(row, width=130, height=12, bg="#0f172a", highlightthickness=0)
            bar.pack(side="left", padx=6)
            rect = bar.create_rectangle(0, 0, 0, 12, fill=ACCENT, width=0)
            pct = tk.Label(row, text="0%", width=5, anchor="e", bg=CARD, fg="#94a3b8", font=("Consolas", 9))
            pct.pack(side="right")
            self.bars.append((bar, rect))
            self.pcts.append(pct)

    def reset_img(self) -> None:
        self.img = Image.new("L", (SIZE, SIZE), 0)
        self.draw = ImageDraw.Draw(self.img)
        self.prev = None

    def reset_pos(self, _e: tk.Event) -> None:
        self.prev = None

    def paint(self, e: tk.Event) -> None:
        cur = (e.x, e.y)
        pts = [self.prev, cur] if self.prev else [cur, cur]
        self.canvas.create_line(*pts[0], *pts[1], fill="#fff", width=R * 2, capstyle=tk.ROUND, smooth=True)
        self.draw.line(pts, fill=255, width=R * 2)
        self.prev = cur
        self.predict()

    def clear(self) -> None:
        self.canvas.delete("all")
        self.reset_img()
        self.hero.config(text="—")
        self.conf.config(text="Нарисуй цифру")
        for (bar, rect), pct in zip(self.bars, self.pcts):
            bar.coords(rect, 0, 0, 0, 12)
            pct.config(text="0%", fg="#94a3b8")

    def predict(self) -> None:
        bbox = self.img.getbbox()
        if bbox is None:
            return

        cropped = self.img.crop(bbox)
        w, h = cropped.size

        scale = 20.0 / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas_28 = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        canvas_28.paste(resized, (paste_x, paste_y))

        x = self.tfm(canvas_28).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1).squeeze(0)

        best = int(probs.argmax().item())
        self.hero.config(text=str(best))
        self.conf.config(text=f"уверенность {probs[best].item() * 100:.1f}%")

        for d, ((bar, rect), pct) in enumerate(zip(self.bars, self.pcts)):
            p = float(probs[d].item())
            bar.coords(rect, 0, 0, int(130 * p), 12)
            bar.itemconfig(rect, fill="#22c55e" if d == best else ACCENT)
            pct.config(text=f"{p * 100:.0f}%", fg=FG if d == best else "#94a3b8")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
