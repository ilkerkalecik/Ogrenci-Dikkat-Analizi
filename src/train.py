"""
EngagementNet eğitimi v3 — Rich terminal UI + Focal Loss + gelişmiş eğitim.

Kullanım:
    python3 train.py --epochs 80 --batch-size 64
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from rich import box
from rich.align import Align
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn, MofNCompleteColumn, Progress,
    TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from model import EngagementNet
from dataset import (
    DAiSEEFeatures, LABEL_ORDER,
    class_weights, label_counts, sample_weights,
    compute_norm_stats, daisee_to_label,
)

console = Console()


# ─────────────────────────── Focal Loss ──────────────────────────────────────

class FocalLoss(nn.Module):
    """Focal Loss — azınlık sınıflarını daha fazla ağırlıklandırır.
    gamma=0 → standart CrossEntropy."""

    def __init__(self, gamma: float = 1.5,
                 weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce.detach())
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ─────────────────────────── Rich Dashboard ──────────────────────────────────

class Dashboard:
    """Eğitim ilerlemesini gösteren canlı terminal arayüzü."""

    _LABEL_COLORS = {
        "DIKKATLI":  "green",
        "HEYECANLI": "yellow",
        "SIKILMIS":  "red",
        "ANLAMAMIS": "cyan",
    }

    def __init__(self, n_epochs: int, steps_per_epoch: int,
                 labels: list[str], device: str, n_params: int,
                 n_train: int, n_val: int):
        self.n_epochs = n_epochs
        self.steps_per_epoch = steps_per_epoch
        self.labels = labels
        self.device = device
        self.n_params = n_params
        self.n_train = n_train
        self.n_val = n_val

        self.cur_epoch = 0
        self.cur_loss  = 0.0
        self.cur_acc   = 0.0
        self.cur_lr    = 0.0
        self._recent: list[float] = []

        self.history: list[dict] = []
        self.best_acc = 0.0
        self.best_f1  = 0.0
        self.best_acc_epoch = 0
        self.best_f1_epoch  = 0

        self.last_per_class: dict | None = None
        self.last_cm: np.ndarray | None = None

        # Progress nesneleri (Live dışında context açılmaz)
        self.epoch_prog = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=50, complete_style="bold blue",
                      finished_style="bold green"),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            expand=False,
        )
        self.batch_prog = Progress(
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=50, complete_style="bold cyan"),
            MofNCompleteColumn(),
            TextColumn("loss=[yellow]{task.fields[loss]:.4f}[/]"),
            TextColumn("acc=[green]{task.fields[acc]:.3f}[/]"),
            TextColumn("lr=[dim]{task.fields[lr]:.2e}[/]"),
            TimeRemainingColumn(),
            expand=False,
        )
        self._ep_task = self.epoch_prog.add_task(
            "Epoch  ", total=n_epochs)
        self._bt_task = self.batch_prog.add_task(
            "Batch  ", total=steps_per_epoch, loss=0.0, acc=0.0, lr=0.0)

    # ── state ────────────────────────────────────────────────────────────────

    def update_batch(self, epoch: int, step: int,
                     loss: float, acc: float, lr: float) -> None:
        self.cur_epoch = epoch
        self.cur_loss  = loss
        self.cur_acc   = acc
        self.cur_lr    = lr
        self._recent.append(loss)
        if len(self._recent) > 30:
            self._recent.pop(0)

        self.epoch_prog.update(self._ep_task, completed=epoch - 1)
        self.batch_prog.update(
            self._bt_task, completed=step,
            loss=float(np.mean(self._recent)) if self._recent else loss,
            acc=acc, lr=lr,
        )

    def add_epoch(self, epoch: int, tr_loss: float, tr_acc: float,
                  val: dict, lr: float, elapsed: float) -> None:
        is_best_acc = val["acc"]      > self.best_acc
        is_best_f1  = val["macro_f1"] > self.best_f1
        if is_best_acc:
            self.best_acc = val["acc"]
            self.best_acc_epoch = epoch
        if is_best_f1:
            self.best_f1 = val["macro_f1"]
            self.best_f1_epoch = epoch

        self.history.append({
            "epoch": epoch,
            "tr_loss": tr_loss, "tr_acc": tr_acc,
            "val_loss": val["loss"], "val_acc": val["acc"],
            "macro_f1": val["macro_f1"],
            "lr": lr, "elapsed": elapsed,
            "is_best_acc": is_best_acc,
            "is_best_f1":  is_best_f1,
        })
        self.last_per_class = {
            "precision": val["precision"],
            "recall":    val["recall"],
            "f1":        val["f1"],
        }
        self.last_cm = val["cm"]

        self.epoch_prog.update(self._ep_task, completed=epoch)
        self.batch_prog.reset(self._bt_task, total=self.steps_per_epoch,
                              loss=0.0, acc=0.0, lr=0.0)
        self._recent.clear()

    # ── render helpers ───────────────────────────────────────────────────────

    def _header(self) -> Panel:
        best_acc_str = (
            f"[bold green]{self.best_acc:.3f}[/] (ep {self.best_acc_epoch})"
            if self.best_acc_epoch else "[dim]—[/]"
        )
        best_f1_str = (
            f"[bold magenta]{self.best_f1:.3f}[/] (ep {self.best_f1_epoch})"
            if self.best_f1_epoch else "[dim]—[/]"
        )
        info = (
            f"  [bold]Cihaz:[/] [cyan]{self.device}[/]   "
            f"[bold]Param:[/] [cyan]{self.n_params:,}[/]   "
            f"[bold]Train:[/] [cyan]{self.n_train:,}[/]   "
            f"[bold]Val:[/] [cyan]{self.n_val:,}[/]   "
            f"[bold]En iyi Acc:[/] {best_acc_str}   "
            f"[bold]En iyi F1:[/] {best_f1_str}  "
        )
        return Panel(
            Align.center(Text.from_markup(info)),
            title="[bold white]⚡  EngagementNet Eğitim Paneli  ⚡",
            border_style="bold blue",
            padding=(0, 1),
        )

    def _metrics_table(self) -> Panel:
        t = Table(
            box=box.ROUNDED, expand=True,
            show_header=True, header_style="bold white on grey23",
            border_style="blue", show_lines=False,
        )
        t.add_column("Ep",      style="cyan",    justify="right",  width=5)
        t.add_column("Tr Loss", style="yellow",  justify="center", width=9)
        t.add_column("Tr Acc",  style="yellow",  justify="center", width=8)
        t.add_column("Vl Loss", style="blue",    justify="center", width=9)
        t.add_column("Vl Acc",  justify="center", width=8)
        t.add_column("Macro F1", justify="center", width=9)
        t.add_column("LR",      style="dim",     justify="center", width=10)
        t.add_column("⏱",       style="dim",     justify="center", width=6)

        for row in self.history[-12:]:
            if row["is_best_acc"] and row["is_best_f1"]:
                badge = "[bold yellow]★★[/]"
            elif row["is_best_acc"]:
                badge = "[bold green] ★[/]"
            elif row["is_best_f1"]:
                badge = "[bold magenta] ★[/]"
            else:
                badge = "  "

            acc = row["val_acc"]
            f1  = row["macro_f1"]
            acc_text = Text(
                f"{acc:.3f}",
                style="bold green" if acc >= 0.85 else ("green" if acc >= 0.75 else ""),
            )
            f1_text = Text(
                f"{f1:.3f}",
                style="bold magenta" if f1 >= 0.80 else ("magenta" if f1 >= 0.70 else ""),
            )
            t.add_row(
                f"{badge}{row['epoch']}",
                f"{row['tr_loss']:.4f}",
                f"{row['tr_acc']:.3f}",
                f"{row['val_loss']:.4f}",
                acc_text, f1_text,
                f"{row['lr']:.2e}",
                f"{row['elapsed']:.0f}s",
            )

        return Panel(t, title="[bold white]Epoch Metrikleri",
                     border_style="blue", padding=(0, 1))

    def _per_class_table(self) -> Table:
        t = Table(
            box=box.SIMPLE_HEAVY, show_header=True,
            header_style="bold white", border_style="dim",
            title=f"Per-Class — epoch {self.cur_epoch}",
            expand=False,
        )
        t.add_column("Sınıf",     width=12)
        t.add_column("Precision", justify="center", width=10)
        t.add_column("Recall",    justify="center", width=9)
        t.add_column("F1",        justify="center", width=9)

        if self.last_per_class is None:
            t.add_row(Text("—", style="dim"), "—", "—", "—")
            return t

        for i, lbl in enumerate(self.labels):
            color = self._LABEL_COLORS.get(lbl, "white")
            p  = self.last_per_class["precision"][i]
            r  = self.last_per_class["recall"][i]
            f1 = self.last_per_class["f1"][i]
            f1_style = "bold green" if f1 >= 0.80 else ("green" if f1 >= 0.65 else "yellow")
            t.add_row(
                Text(lbl, style=color),
                Text(f"{p:.3f}"),
                Text(f"{r:.3f}"),
                Text(f"{f1:.3f}", style=f1_style),
            )
        return t

    def _cm_table(self) -> Table:
        if self.last_cm is None:
            t = Table(box=box.SIMPLE, title="Confusion Matrix", expand=False)
            t.add_column("—")
            t.add_row(Text("Henüz veri yok", style="dim"))
            return t

        cm    = self.last_cm
        n     = cm.shape[0]
        short = [lbl[:8] for lbl in self.labels]

        t = Table(
            box=box.SIMPLE_HEAVY, show_header=True,
            header_style="bold white", border_style="dim",
            title="Confusion Matrix",
            expand=False,
        )
        t.add_column("Gerçek \\ Tahmin", style="bold", width=12)
        for s in short:
            t.add_column(s, justify="right", width=9)

        for i in range(n):
            color = self._LABEL_COLORS.get(self.labels[i], "white")
            cells: list[Text] = []
            for j in range(n):
                val = int(cm[i, j])
                style = "bold green" if i == j else "dim"
                cells.append(Text(str(val), style=style))
            t.add_row(Text(short[i], style=color), *cells)

        return t

    def render(self) -> Group:
        parts: list = [
            self._header(),
            self.epoch_prog,
            self.batch_prog,
            Rule(style="dim blue"),
            self._metrics_table(),
        ]
        if self.last_per_class is not None:
            parts.append(
                Panel(
                    Columns([self._per_class_table(), self._cm_table()],
                             expand=True),
                    border_style="dim",
                    padding=(0, 1),
                )
            )
        return Group(*parts)


# ─────────────────────────── Yardımcılar ─────────────────────────────────────

def pick_device(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def per_class_metrics(cm: np.ndarray) -> dict:
    n = cm.shape[0]
    precision = np.zeros(n)
    recall    = np.zeros(n)
    f1        = np.zeros(n)
    for k in range(n):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        precision[k] = tp / (tp + fp) if (tp + fp) else 0.0
        recall[k]    = tp / (tp + fn) if (tp + fn) else 0.0
        denom = precision[k] + recall[k]
        f1[k] = 2 * precision[k] * recall[k] / denom if denom else 0.0
    return {
        "precision": precision.tolist(),
        "recall":    recall.tolist(),
        "f1":        f1.tolist(),
        "macro_f1":  float(f1.mean()),
    }


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    if alpha <= 0.0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


# ─────────────────────────── Eğitim / Değerlendirme ─────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scheduler,
                    device, epoch, mixup_alpha, clip_grad,
                    dashboard: Dashboard, live: Live) -> tuple[float, float]:
    model.train()
    losses, correct, total = [], 0, 0

    for step, (x, y, _) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if mixup_alpha > 0:
            x_mix, y_a, y_b, lam = mixup(x, y, alpha=mixup_alpha)
            logits = model(x_mix)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
        else:
            logits = model(x)
            loss = criterion(logits, y)

        loss.backward()
        if clip_grad and clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            preds = logits.argmax(-1)
            correct += (preds == y).sum().item()
            total   += y.numel()
        losses.append(loss.item())

        dashboard.update_batch(
            epoch=epoch, step=step,
            loss=float(np.mean(losses[-20:])),
            acc=correct / max(total, 1),
            lr=optimizer.param_groups[0]["lr"],
        )
        live.update(dashboard.render())

    return float(np.mean(losses)), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, n_classes,
             dashboard: Dashboard, live: Live) -> dict:
    model.eval()
    losses, correct, total = [], 0, 0
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for step, (x, y, _) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(-1)

        correct += (preds == y).sum().item()
        total   += y.numel()
        losses.append(loss.item())
        for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
            cm[t, p] += 1

        dashboard.batch_prog.update(
            dashboard._bt_task, completed=step,
            loss=float(np.mean(losses[-20:])),
            acc=correct / max(total, 1),
            lr=dashboard.cur_lr,
        )
        live.update(dashboard.render())

    metrics = per_class_metrics(cm)
    return {"loss": float(np.mean(losses)),
            "acc": correct / max(total, 1),
            "cm": cm, **metrics}


# ─────────────────────────── Main ────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="EngagementNet v3 — Rich TUI + Focal Loss")
    ap.add_argument("--features-dir",    type=Path, default=Path("../data/features"))
    ap.add_argument("--out",             type=Path, default=Path("../models/engagement.pt"))
    ap.add_argument("--out-f1",          type=Path, default=Path("../models/engagement_best_f1.pt"))
    ap.add_argument("--history",         type=Path, default=Path("../models/history.json"))
    ap.add_argument("--norm-stats",      type=Path, default=Path("../models/norm_stats.npz"))
    ap.add_argument("--epochs",          type=int,   default=80)
    ap.add_argument("--batch-size",      type=int,   default=64)
    ap.add_argument("--lr",              type=float, default=2e-4)
    ap.add_argument("--weight-decay",    type=float, default=1e-4)
    ap.add_argument("--warmup-epochs",   type=int,   default=4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--focal-gamma",     type=float, default=1.5,
                    help="Focal Loss gamma (0=CrossEntropy)")
    ap.add_argument("--mixup-alpha",     type=float, default=0.0)
    ap.add_argument("--clip-grad",       type=float, default=1.0)
    ap.add_argument("--patience",        type=int,   default=20)
    ap.add_argument("--sampler",         type=str,   default="weighted",
                    choices=["weighted", "shuffle"])
    ap.add_argument("--sampler-mode",    type=str,   default="sqrt",
                    choices=["sqrt", "inv", "none"])
    ap.add_argument("--class-weight-mode", type=str, default="auto",
                    choices=["auto", "sqrt", "inv", "none"])
    ap.add_argument("--device",          type=str,   default="auto")
    ap.add_argument("--num-workers",     type=int,   default=2)
    ap.add_argument("--seed",            type=int,   default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = pick_device(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # ── Norm stats ────────────────────────────────────────────────────────────
    _tmp = DAiSEEFeatures(args.features_dir / "train", augment=False)
    if args.norm_stats.exists():
        _ns = np.load(args.norm_stats)
        norm_mean, norm_std = _ns["mean"], _ns["std"]
    else:
        console.print("[yellow]Norm istatistikleri hesaplanıyor…[/]")
        norm_mean, norm_std = compute_norm_stats(_tmp)
        np.savez(args.norm_stats, mean=norm_mean, std=norm_std)
        console.print(f"[green]Kaydedildi:[/] {args.norm_stats}")
    norm_stats = (norm_mean, norm_std)

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = DAiSEEFeatures(args.features_dir / "train",
                              augment=True,  norm_stats=norm_stats)
    val_ds   = DAiSEEFeatures(args.features_dir / "validation",
                              augment=False, norm_stats=norm_stats)

    tr_counts = label_counts(train_ds)
    console.print(
        "[bold]Train sınıf dağılımı:[/] " +
        "  ".join(f"[cyan]{l}[/]=[yellow]{int(c)}[/]"
                  for l, c in zip(LABEL_ORDER, tr_counts))
    )

    if args.sampler == "weighted":
        sw = sample_weights(train_ds, mode=args.sampler_mode)
        sampler = WeightedRandomSampler(sw, num_samples=len(sw), replacement=True)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.num_workers, drop_last=True,
                              pin_memory=(device == "cuda"))
    else:
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True,
                              pin_memory=(device == "cuda"))

    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=(device == "cuda"))

    # ── Model ─────────────────────────────────────────────────────────────────
    n_classes  = len(LABEL_ORDER)
    n_features = train_ds[0][0].shape[-1]
    model = EngagementNet(n_features=n_features, n_classes=n_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # ── Loss ──────────────────────────────────────────────────────────────────
    cw_mode = args.class_weight_mode
    if cw_mode == "auto":
        cw_mode = "none" if args.sampler == "weighted" else "sqrt"
    cls_w = class_weights(train_ds, mode=cw_mode).to(device)

    criterion = FocalLoss(
        gamma=args.focal_gamma,
        weight=cls_w,
        label_smoothing=args.label_smoothing,
    )

    # ── Optimizer + Scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(train_dl))
    warmup_steps    = args.warmup_epochs * steps_per_epoch
    total_steps     = args.epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # ── Dashboard + Live ─────────────────────────────────────────────────────
    dash = Dashboard(
        n_epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        labels=LABEL_ORDER,
        device=device,
        n_params=n_params,
        n_train=len(train_ds),
        n_val=len(val_ds),
    )

    history = {
        "epochs": [], "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_macro_f1": [],
        "val_per_class": [], "lr": [], "epoch_time_sec": [],
    }

    best_val_acc = -1.0
    best_val_f1  = -1.0
    epochs_no_improve = 0

    with Live(dash.render(), refresh_per_second=8, console=console) as live:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()

            # Batch progress resetle
            dash.batch_prog.reset(
                dash._bt_task, total=steps_per_epoch, loss=0.0, acc=0.0, lr=0.0)

            tr_loss, tr_acc = train_one_epoch(
                model, train_dl, criterion, optimizer, scheduler,
                device, epoch,
                args.mixup_alpha, args.clip_grad,
                dash, live,
            )

            # Validation: batch_task'ı val için yeniden kullan
            dash.batch_prog.update(dash._bt_task, description="Val    ")
            dash.batch_prog.reset(
                dash._bt_task, total=len(val_dl), loss=0.0, acc=0.0, lr=dash.cur_lr)

            val = evaluate(model, val_dl, criterion, device, n_classes, dash, live)
            elapsed = time.time() - t0
            cur_lr  = optimizer.param_groups[0]["lr"]

            dash.add_epoch(epoch, tr_loss, tr_acc, val, cur_lr, elapsed)
            dash.batch_prog.update(dash._bt_task, description="Batch  ")
            live.update(dash.render())

            # History
            history["epochs"].append(epoch)
            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_loss"].append(val["loss"])
            history["val_acc"].append(val["acc"])
            history["val_macro_f1"].append(val["macro_f1"])
            history["val_per_class"].append({
                "precision": val["precision"],
                "recall":    val["recall"],
                "f1":        val["f1"],
            })
            history["lr"].append(cur_lr)
            history["epoch_time_sec"].append(elapsed)

            with open(args.history, "w", encoding="utf-8") as fp:
                json.dump(history, fp, indent=2)

            improved = False
            if val["acc"] > best_val_acc:
                best_val_acc = val["acc"]
                torch.save(model.state_dict(), args.out)
                improved = True
            if val["macro_f1"] > best_val_f1:
                best_val_f1 = val["macro_f1"]
                torch.save(model.state_dict(), args.out_f1)
                improved = True

            if improved:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= args.patience:
                    live.update(dash.render())
                    break

    # ── Özet ─────────────────────────────────────────────────────────────────
    console.print()
    console.rule("[bold green]Eğitim Tamamlandı")
    console.print(f"  [bold]En iyi val_acc:[/]      [bold green]{best_val_acc:.4f}[/]")
    console.print(f"  [bold]En iyi val_macro_f1:[/] [bold magenta]{best_val_f1:.4f}[/]")
    console.print(f"  [bold]Model (acc):[/]         {args.out}")
    console.print(f"  [bold]Model (f1):[/]          {args.out_f1}")
    console.print(f"  [bold]History:[/]             {args.history}")

    if best_val_acc >= 0.85:
        console.print(
            "\n  [bold green]✓ Hedef doğruluk (%85) aşıldı![/]"
        )
    else:
        console.print(
            f"\n  [yellow]↳ Hedef %85'e ulaşılamadı "
            f"(mevcut: %{best_val_acc*100:.1f}). "
            f"Daha fazla epoch veya --sampler-mode inv deneyin.[/]"
        )


if __name__ == "__main__":
    main()
