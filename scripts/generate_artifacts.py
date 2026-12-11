#!/usr/bin/env python3
"""Regenerate report figures and PDF from the saved aggregate CSV only."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results/processed/benchmark_summary.csv"
REPORT_PATH = ROOT / "rapport/Rapport_TP1.pdf"
REPO_URL = "https://github.com/owel569/TP-1-d-ploiement-IA-CPU-et-GPU-"

REQUIRED_FIELDS = {
    "id",
    "label",
    "platform",
    "pipeline",
    "precision",
    "role",
    "build_time_s",
    "throughput_mean_img_s",
    "throughput_std_img_s",
    "throughput_min_img_s",
    "throughput_max_img_s",
    "batch_latency_mean_ms",
    "batch_latency_std_ms",
    "batch_latency_min_ms",
    "batch_latency_max_ms",
    "top1_proxy",
    "agreement_with_reference",
    "max_abs_logit_diff",
    "source_notebook",
    "source_cell",
}


def load_rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV fields are missing: {sorted(missing)}")
        rows = list(reader)
    if len(rows) != 9:
        raise ValueError(f"Expected 9 saved configurations, found {len(rows)}")
    if any(row["platform"] not in {"cpu", "gpu"} for row in rows):
        raise ValueError("Unexpected platform value in the aggregate CSV")
    if any(not row["source_notebook"] or not row["source_cell"] for row in rows):
        raise ValueError("Every aggregate row must cite its saved notebook cell")
    for row in rows:
        for key in (
            "throughput_mean_img_s",
            "throughput_std_img_s",
            "batch_latency_mean_ms",
            "batch_latency_std_ms",
        ):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"Invalid numeric value for {row['id']}:{key}")
    return rows


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    return None if value == "" else float(value)


def short_label(row: dict[str, str], include_platform: bool = False) -> str:
    label = row["label"].removeprefix("CPU ").removeprefix("GPU ")
    if include_platform:
        return f"{row['platform'].upper()} {label}"
    return label


def role_hatch(role: str) -> str:
    return {"baseline": "//", "variant": ".."}.get(role, "")


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "savefig.bbox": "tight",
        }
    )


def save_bar_chart(
    rows: list[dict[str, str]],
    platform: str,
    value_key: str,
    error_key: str,
    title: str,
    ylabel: str,
    output: Path,
) -> None:
    subset = [row for row in rows if row["platform"] == platform]
    labels = [short_label(row) for row in subset]
    values = [float(row[value_key]) for row in subset]
    errors = [float(row[error_key]) for row in subset]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    bars = ax.bar(
        np.arange(len(subset)),
        values,
        yerr=errors,
        capsize=4,
        color="#3977a8",
        edgecolor="#18364d",
        linewidth=0.8,
    )
    for bar, row in zip(bars, subset):
        bar.set_hatch(role_hatch(row["role"]))
    ax.set_xticks(np.arange(len(labels)), labels, rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.text(
        0.99,
        0.98,
        "Barres d’erreur : écart-type (5 exécutions)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def generate_figures(rows: list[dict[str, str]]) -> list[Path]:
    set_plot_style()
    output_paths: list[Path] = []

    specs = [
        (
            "cpu",
            "throughput_mean_img_s",
            "throughput_std_img_s",
            "Débits mesurés — CPU",
            "Débit (images/s)",
            ROOT / "figures/debit/debit_cpu.png",
        ),
        (
            "gpu",
            "throughput_mean_img_s",
            "throughput_std_img_s",
            "Débits mesurés — GPU",
            "Débit (images/s)",
            ROOT / "figures/debit/debit_gpu.png",
        ),
        (
            "cpu",
            "batch_latency_mean_ms",
            "batch_latency_std_ms",
            "Latence moyenne d’un batch de 10 images — CPU",
            "Latence (ms / batch)",
            ROOT / "figures/latence/latence_cpu_batch.png",
        ),
        (
            "gpu",
            "batch_latency_mean_ms",
            "batch_latency_std_ms",
            "Latence moyenne d’un batch de 10 images — GPU",
            "Latence (ms / batch)",
            ROOT / "figures/latence/latence_gpu_batch.png",
        ),
    ]
    for platform, value, error, title, ylabel, output in specs:
        output.parent.mkdir(parents=True, exist_ok=True)
        save_bar_chart(rows, platform, value, error, title, ylabel, output)
        output_paths.append(output)

    names = [short_label(row, include_platform=True) for row in rows]
    positions = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.bar(
        positions - width / 2,
        [100 * float(row["top1_proxy"]) for row in rows],
        width,
        label="Top-1 proxy (agrégation ImageNet/CIFAR-10)",
        color="#d58a32",
    )
    ax.bar(
        positions + width / 2,
        [100 * float(row["agreement_with_reference"]) for row in rows],
        width,
        label="Accord avec eager CPU",
        color="#4d8c68",
    )
    ax.set_xticks(positions, names, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Pourcentage (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Top-1 proxy et accord numérique — interprétation limitée")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    precision_path = ROOT / "figures/precision/precision_proxy_et_accord.png"
    precision_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(precision_path, dpi=170)
    plt.close(fig)
    output_paths.append(precision_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].set_title("CPU")
    axes[0].text(
        0.5,
        0.5,
        "Données indisponibles\nRAPL inaccessible dans les sorties",
        ha="center",
        va="center",
        transform=axes[0].transAxes,
        fontsize=10,
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    gpu_rows = [row for row in rows if row["platform"] == "gpu"]
    gpu_energy = [number(row, "energy_per_image_mean_j") for row in gpu_rows]
    gpu_energy_std = [number(row, "energy_per_image_std_j") for row in gpu_rows]
    if any(value is None for value in gpu_energy + gpu_energy_std):
        raise ValueError("GPU energy data are expected from the saved aggregate table")
    bars = axes[1].bar(
        np.arange(len(gpu_rows)),
        gpu_energy,
        yerr=gpu_energy_std,
        capsize=4,
        color="#7b6aa6",
        edgecolor="#372d55",
    )
    for bar, row in zip(bars, gpu_rows):
        bar.set_hatch(role_hatch(row["role"]))
    axes[1].set_xticks(
        np.arange(len(gpu_rows)),
        [short_label(row) for row in gpu_rows],
        rotation=18,
        ha="right",
    )
    axes[1].set_title("GPU — NVML")
    axes[1].set_ylabel("Énergie (J / image)")
    axes[1].text(
        0.99,
        0.98,
        "Barres d’erreur : écart-type",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("Énergie mesurée; plateformes séparées", fontsize=12)
    fig.tight_layout()
    energy_path = ROOT / "figures/energie/energie_gpu_cpu_indisponible.png"
    energy_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(energy_path, dpi=170)
    plt.close(fig)
    output_paths.append(energy_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, platform in zip(axes, ("cpu", "gpu")):
        subset = [row for row in rows if row["platform"] == platform]
        x = np.arange(len(subset))
        stdev = [float(row["throughput_std_img_s"]) for row in subset]
        cv = [
            100 * float(row["throughput_std_img_s"]) / float(row["throughput_mean_img_s"])
            for row in subset
        ]
        bars = ax.bar(x, stdev, color="#548b8d", edgecolor="#244c4e")
        for bar, row in zip(bars, subset):
            bar.set_hatch(role_hatch(row["role"]))
        ax.set_xticks(x, [short_label(row) for row in subset], rotation=18, ha="right")
        ax.set_title(platform.upper())
        ax.set_ylabel("Écart-type du débit (images/s)")
        ax.grid(axis="x", visible=False)
        for bar, cv_value in zip(bars, cv):
            ax.annotate(
                f"CV {cv_value:.2f}%",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=0,
            )
    fig.suptitle("Variabilité entre cinq exécutions — CV = écart-type / moyenne", fontsize=12)
    fig.tight_layout()
    variability_path = ROOT / "figures/variabilite/ecarts_types_cv.png"
    variability_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(variability_path, dpi=170)
    plt.close(fig)
    output_paths.append(variability_path)
    return output_paths


def build_pdf(rows: list[dict[str, str]], figure_paths: list[Path]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            leading=25,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading1"],
            textColor=colors.HexColor("#18364d"),
            spaceBefore=9,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subsection",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#285d7e"),
            spaceBefore=7,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableCell",
            parent=styles["BodyText"],
            fontSize=7,
            leading=8.5,
        )
    )

    def p(text: str, style: str = "BodyText") -> Paragraph:
        text = text.translate(
            str.maketrans(
                {
                    "\u2011": "-",
                    "\u2013": "-",
                    "\u2014": "-",
                }
            )
        )
        return Paragraph(text, styles[style])

    def table(data: list[list[str]], widths: list[float], font_size: int = 7) -> Table:
        wrapped = [
            [
                value if isinstance(value, Paragraph) else p(escape(str(value)), "TableCell")
                for value in row
            ]
            for row in data
        ]
        result = Table(wrapped, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18364d")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b7c5ce")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f7")]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ]
            )
        )
        return result

    def figure(path: Path, caption: str) -> list:
        image = Image(str(path))
        image.drawWidth = 17.0 * cm
        image.drawHeight = image.drawWidth * image.imageHeight / image.imageWidth
        if image.drawHeight > 8.7 * cm:
            image.drawHeight = 8.7 * cm
            image.drawWidth = image.drawHeight * image.imageWidth / image.imageHeight
        return [image, p(escape(caption), "Small"), Spacer(1, 0.25 * cm)]

    styles["BodyText"].leading = 13
    styles["BodyText"].spaceAfter = 5
    story: list = [
        Spacer(1, 2.1 * cm),
        p("TRAVAIL PRATIQUE — DÉPLOIEMENT DE L’INTELLIGENCE ARTIFICIELLE", "TitleCenter"),
        p("Optimisation d’un modèle de vision sur CPU et GPU", "TitleCenter"),
        Spacer(1, 1.2 * cm),
        p("<b>Rapport TP1</b>", "TitleCenter"),
        Spacer(1, 1.1 * cm),
        p("<b>Étudiant :</b> À compléter"),
        p("<b>Enseignant :</b> À compléter"),
        p("<b>Établissement :</b> À compléter"),
        p("<b>Date de soutenance :</b> À compléter"),
        Spacer(1, 1.3 * cm),
        p(
            "Rapport établi à partir des sorties enregistrées dans le dépôt. "
            "Aucun benchmark n’a été relancé et aucune donnée expérimentale n’a été fabriquée.",
            "BodyText",
        ),
        PageBreak(),
        p("Résumé", "Section"),
        p(
            "Ce TP compare quatre voies de déploiement d’un ResNet-18 pré-entraîné ImageNet : "
            "ONNX/OpenVINO et PyTorch compilé sur CPU, puis ONNX/TensorRT et PyTorch compilé sur GPU. "
            "Les débits rapportés sont les agrégats sauvegardés dans les notebooks. Le meilleur débit "
            "CPU sauvegardé est celui d’OpenVINO (17,37 images/s); côté GPU, TensorRT FP16 atteint "
            "2 963,64 images/s. La valeur de 66 % correspond à une agrégation manuelle de logits "
            "ImageNet vers CIFAR-10 et ne représente pas une précision CIFAR-10 standard.",
        ),
        p(
            "Les données JSON/ZIP brutes ne sont pas présentes dans le dépôt. Les sorties de notebooks "
            "restent archivées et ont servi de source à un CSV agrégé traçable, utilisé pour les figures "
            "et ce rapport. Énergie CPU : données indisponibles, faute d’accès RAPL.",
        ),
        p("1. Contexte et objectifs", "Section"),
        p(
            "L’objectif est d’étudier le coût et les performances de formats et runtimes d’inférence "
            "différents, sans confondre compilation, transfert de données et calcul du modèle. Les "
            "comparaisons sont réalisées séparément par plateforme; les environnements CPU et GPU "
            "consignés ne sont pas identiques.",
        ),
        p("2. Matériel, modèle et données", "Section"),
        p(
            "<b>CPU observé :</b> Intel Xeon CPU annoncé à 2,20 GHz, 2 CPU et un thread PyTorch. "
            "<b>GPU observé :</b> NVIDIA Tesla T4, hôte Intel Xeon annoncé à 2,00 GHz, CUDA 13.0, "
            "cuDNN 92800 et pilote 580.82.07. Les sorties indiquent Python 3.13.18/PyTorch "
            "2.14.1+cpu/Torchvision 0.29.1+cpu pour CPU, et Python 3.13.16/PyTorch "
            "2.14.1+cu130/Torchvision 0.29.1+cu130 pour GPU; TensorRT 11.5.0.63 est indiqué "
            "dans son notebook. OpenVINO indique 2026.4.1 dans sa sortie.",
        ),
        p(
            "Le modèle est un ResNet-18 avec poids IMAGENET1K_V1 (1 000 logits). Les notebooks "
            "choisissent 50 images du jeu de test CIFAR-10 à partir d’une graine 42, les redimensionnent "
            "à 224 × 224 et utilisent la normalisation ImageNet. Le hash d’indices sauvegardé est "
            "3fb089145f7501be08d1825dfa25324f.",
        ),
        p("3. Protocole expérimental", "Section"),
        p(
            "Les paramètres sauvegardés sont batch de 10 images, 5 passes de chauffe, 5 exécutions "
            "indépendantes et 10 passes de 50 images par exécution. Le débit est calculé sur l’ensemble "
            "de l’exécution; l’écart-type est celui des cinq mesures. La latence batch est la moyenne "
            "des durées de batches. Les fonctions d’inférence GPU acceptent les entrées CPU et renvoient "
            "les logits CPU : transferts inclus. Le runner TensorRT utilise un lancement asynchrone puis "
            "`.cpu()`, qui synchronise le flux. Détails : "
            '<link href="https://github.com/owel569/TP-1-d-ploiement-IA-CPU-et-GPU-/blob/main/docs/protocole_experimental.md" color="blue">protocole complet</link>.',
        ),
        p("4. Les quatre pipelines", "Section"),
        p(
            "<b>CPU 1 — ONNX/OpenVINO :</b> export ONNX de ResNet-18 puis compilation OpenVINO sur "
            "CPU avec indice de performance latence. La préparation agrégée additionne export et compile.",
        ),
        p(
            "<b>CPU 2 — torch.compile/TorchScript :</b> `torch.compile` avec backend Inductor est le "
            "pipeline principal; TorchScript trace le modèle, le fige et applique "
            "`optimize_for_inference`. Les temps de préparation ne couvrent pas le même périmètre.",
        ),
        p(
            "<b>GPU 1 — TensorRT :</b> export ONNX, parsing et construction d’un moteur FP32, puis "
            "variante FP16. Le champ build agrégé ajoute l’export ONNX au build du moteur. La conversion "
            "ONNX FP16 n’est pas comprise dans ce champ.",
        ),
        p(
            "<b>GPU 2 — PyTorch compilé :</b> `torch.compile`/Inductor est comparé au eager; TorchScript "
            "est la variante. Le premier appel et les appels initiaux compris dans les cellules de "
            "préparation rendent les durées de compilation non directement comparables aux builds moteur.",
        ),
        p("5. Résultats de débit, latence et préparation", "Section"),
    ]

    gain_labels = {
        "cpu1_pytorch_onnx_openvino": "OpenVINO",
        "cpu2_pytorch_torchcompile": "torch.compile",
        "cpu2_pytorch_torchscript": "TorchScript",
        "gpu1_pytorch_onnx_tensorrt_fp32": "TensorRT FP32",
        "gpu1_pytorch_onnx_tensorrt_fp16": "TensorRT FP16",
        "gpu2_pytorch_torchcompile": "torch.compile",
        "gpu2_pytorch_torchscript": "TorchScript",
    }
    for platform in ("cpu", "gpu"):
        subset = [row for row in rows if row["platform"] == platform]
        base = next(row for row in subset if row["role"] == "baseline")
        story.append(p(f"Résultats {platform.upper()}", "Subsection"))
        data = [[
            "Configuration",
            "Build (s)",
            "Débit moy. ± ET (img/s)",
            "Min–max débit",
            "Latence batch moy. ± ET (ms)",
            "Min–max latence",
        ]]
        for row in subset:
            mean = float(row["throughput_mean_img_s"])
            std = float(row["throughput_std_img_s"])
            if row["role"] == "baseline":
                gain = "référence"
            else:
                ratio = mean / float(base["throughput_mean_img_s"])
                gain = f"{gain_labels[row['id']]} : {100 * (ratio - 1):+.2f}%"
            data.append(
                [
                    p(
                        f"{escape(short_label(row))}<br/><font size='6'>{escape(gain)}</font>",
                        "TableCell",
                    ),
                    f"{float(row['build_time_s']):.3f}",
                    f"{mean:.3f} ± {std:.3f}",
                    f"{float(row['throughput_min_img_s']):.3f}–{float(row['throughput_max_img_s']):.3f}",
                    f"{float(row['batch_latency_mean_ms']):.3f} ± {float(row['batch_latency_std_ms']):.3f}",
                    f"{float(row['batch_latency_min_ms']):.3f}–{float(row['batch_latency_max_ms']):.3f}",
                ]
            )
        story.append(
            table(
                data,
                [3.2 * cm, 1.5 * cm, 3.0 * cm, 2.5 * cm, 3.2 * cm, 2.5 * cm],
            )
        )
        story.append(Spacer(1, 0.35 * cm))
        story.append(
            p(
                f"Référence eager {platform.upper()}: {float(base['throughput_mean_img_s']):.6f} images/s. "
                "Accélération = débit optimisé / débit eager; gain (%) = (accélération − 1) × 100. "
                "Le build est un temps de préparation mesuré, dont le périmètre varie selon le pipeline.",
                "Small",
            )
        )

    story.extend(
        [
            PageBreak(),
            p("6. Figures des résultats enregistrés", "Section"),
        ]
    )
    captions = {
        "debit_cpu.png": "Débits CPU, avec écart-type des cinq exécutions.",
        "debit_gpu.png": "Débits GPU; FP32 et FP16 TensorRT sont séparés.",
        "latence_cpu_batch.png": "Latence moyenne par batch de 10 images sur CPU.",
        "latence_gpu_batch.png": "Latence moyenne par batch de 10 images sur GPU.",
        "precision_proxy_et_accord.png": "Le Top-1 affiché est une mesure proxy; voir la section de validité scientifique.",
        "energie_gpu_cpu_indisponible.png": "NVML GPU et absence de mesure CPU RAPL.",
        "ecarts_types_cv.png": "Écarts-types de débit; CV dérivé par écart-type / moyenne.",
    }
    for image_path in figure_paths:
        story.extend(figure(image_path, captions[image_path.name]))

    story.extend(
        [
            PageBreak(),
            p("7. Validité de l’évaluation de précision", "Section"),
            p(
                "La sortie de la tête du ResNet-18 est de dimension 1 000 (ImageNet), et non 10 "
                "(CIFAR-10). Le notebook regroupe manuellement certains indices ImageNet par classe "
                "CIFAR-10 puis prend le maximum de logits dans chaque groupe. Les groupes sont inégaux : "
                "airplane 3; automobile 9; bird 59; cat 5; deer 3; dog 118; frog 3; horse 2; ship 13; "
                "truck 7. La règle du maximum donne un avantage possible aux groupes de grande taille.",
            ),
            p("Groupes d’indices réellement codés", "Subsection"),
        ]
    )
    group_data = [
        ["Classe CIFAR-10", "Indices ImageNet utilisés (range Python, borne finale exclue)", "Taille"],
        ["airplane", "404, 895, 908", "3"],
        ["automobile", "436, 468, 511, 609, 627, 656, 661, 751, 817", "9"],
        ["bird", "range(7,25) + range(80,101) + range(127,147)", "59"],
        ["cat", "281, 282, 283, 284, 285", "5"],
        ["deer", "351, 352, 353", "3"],
        ["dog", "range(151,269)", "118"],
        ["frog", "30, 31, 32", "3"],
        ["horse", "339, 603", "2"],
        ["ship", "403, 472, 484, 510, 554, 625, 628, 724, 780, 814, 833, 871, 914", "13"],
        ["truck", "555, 569, 675, 717, 734, 864, 867", "7"],
    ]
    story.extend(
        [
            table(group_data, [3.0 * cm, 11.6 * cm, 1.0 * cm]),
            Spacer(1, 0.3 * cm),
            p(
                "Le Top-1 sauvegardé est 66 % pour chaque configuration sur les 50 images. Il s’agit "
                "d’un proxy issu de cette agrégation et non d’une vraie précision Top-1 CIFAR-10. "
                "L’accord avec le pipeline de référence est de 100 %; il mesure la concordance des "
                "prédictions selon la même agrégation, pas la justesse du classifieur. TensorRT FP16 "
                "a un écart absolu maximal de logits de 0,064439, malgré cet accord agrégé.",
            ),
            p(
                "Perspective : évaluer un modèle doté d’une tête CIFAR-10 adaptée, avec un protocole "
                "validé. Cette nouvelle expérience n’a pas été exécutée.",
            ),
            p("Indicateurs enregistrés par configuration", "Subsection"),
        ]
    )
    accuracy_data = [[
        "Configuration",
        "Top-1 proxy",
        "Accord réf.",
        "Écart max logits",
        "Énergie moy. ± ET (J/image)",
    ]]
    for row in rows:
        energy_mean = number(row, "energy_per_image_mean_j")
        energy_std = number(row, "energy_per_image_std_j")
        energy = (
            "Non mesuré"
            if energy_mean is None or energy_std is None
            else f"{energy_mean:.6f} ± {energy_std:.6f}"
        )
        accuracy_data.append(
            [
                short_label(row, include_platform=True),
                f"{100 * float(row['top1_proxy']):.1f}%",
                f"{100 * float(row['agreement_with_reference']):.1f}%",
                f"{float(row['max_abs_logit_diff']):.6f}",
                energy,
            ]
        )
    story.extend(
        [
            table(accuracy_data, [4.1 * cm, 2.3 * cm, 2.3 * cm, 3.0 * cm, 4.0 * cm]),
            p("8. Énergie", "Section"),
        ]
    )
    energy_data = [[
        "Configuration GPU",
        "Énergie moy. ± ET (J/image)",
        "Min–max (J/image)",
        "Puissance moyenne (W)",
    ]]
    for row in [row for row in rows if row["platform"] == "gpu"]:
        energy_data.append(
            [
                short_label(row),
                f"{float(row['energy_per_image_mean_j']):.6f} ± {float(row['energy_per_image_std_j']):.6f}",
                f"{float(row['energy_per_image_min_j']):.6f}–{float(row['energy_per_image_max_j']):.6f}",
                f"{float(row['power_mean_w']):.3f}",
            ]
        )
    story.append(table(energy_data, [4.2 * cm, 5.0 * cm, 4.0 * cm, 3.0 * cm]))
    story.append(
        p(
            "L’énergie GPU est lue via NVML et peut inclure une activité extérieure au benchmark. "
            "RAPL n’était pas accessible sur CPU; aucune valeur énergétique CPU n’est disponible.",
        )
    )

    story.extend(
        [
            p("9. Discussion et limites", "Section"),
            p(
                "OpenVINO a le débit moyen CPU le plus élevé parmi les configurations sauvegardées "
                "(+45,27 % vs eager CPU). TensorRT FP32 est +26,34 % vs eager GPU et TensorRT FP16 "
                "+221,76 %; GPU `torch.compile` est −4,41 % et TorchScript +14,42 %. Ces constats "
                "concernent les seuls runtimes enregistrés et les cinq essais considérés; ils ne "
                "permettent pas de généraliser aux autres matériels.",
            ),
            p(
                "Les mesures CPU et GPU proviennent de runtimes différents, avec des fréquences CPU "
                "déclarées différentes. Les sessions exactes et l’activité concurrente GPU ne sont "
                "pas disponibles. Les transferts CPU/GPU sont compris dans les mesures. Les temps de "
                "build incluent des étapes distinctes selon les notebooks; la conversion FP16 ONNX "
                "est omise du build agrégé FP16.",
            ),
            p("10. Conclusion", "Section"),
            p(
                "Les sorties archivées montrent des écarts nets entre les pipelines de ce TP, notamment "
                "le débit TensorRT FP16 et le gain CPU OpenVINO. La variabilité observée est présentée "
                "avec les écarts-types et les étendues des cinq exécutions. L’interprétation doit rester "
                "bornée au matériel et au protocole consignés, et la précision doit rester qualifiée "
                "de proxy. Aucune valeur manquante n’a été imputée.",
            ),
            p("11. Perspectives et annexes", "Section"),
            p(
                "Perspectives : modèle CIFAR-10 natif, sessions et environnements identifiés, mesures "
                "répétées contrôlées, exports JSON versionnés et énergie CPU accessible. Les informations "
                "personnelles sont à compléter; les sessions Colab et les archives brutes restent à vérifier.",
            ),
            p("<b>Notebooks et documents techniques</b>"),
        ]
    )
    notebook_links = [
        ("Pipeline CPU 1 — ONNX/OpenVINO", "notebooks/01_CPU_ONNX_OpenVINO.ipynb"),
        ("Pipeline CPU 2 — torch.compile/TorchScript", "notebooks/02_CPU_TorchCompile_TorchScript.ipynb"),
        ("Pipeline GPU 1 — ONNX/TensorRT", "notebooks/03_GPU_ONNX_TensorRT.ipynb"),
        ("Pipeline GPU 2 — torch.compile/TorchScript", "notebooks/04_GPU_TorchCompile_TorchScript.ipynb"),
        ("Comparaison historique", "notebooks/05_Comparaison_Globale.ipynb"),
    ]
    for label, path in notebook_links:
        url = f"{REPO_URL}/blob/main/{path}"
        story.append(p(f'<link href="{url}" color="blue">{escape(label)}</link>', "Small"))
    story.append(
        p(
            '<link href="https://github.com/owel569/TP-1-d-ploiement-IA-CPU-et-GPU-/blob/main/docs/methodologie.md" color="blue">Méthodologie détaillée</link>'
            " · "
            '<link href="https://github.com/owel569/TP-1-d-ploiement-IA-CPU-et-GPU-/blob/main/docs/limites_et_interpretation.md" color="blue">Limites et interprétation</link>',
            "Small",
        )
    )

    def footer(canvas, document) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#b7c5ce"))
        canvas.line(1.7 * cm, 1.25 * cm, A4[0] - 1.7 * cm, 1.25 * cm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52636d"))
        canvas.drawString(1.7 * cm, 0.9 * cm, "TP1 — Déploiement IA CPU/GPU")
        canvas.drawRightString(A4[0] - 1.7 * cm, 0.9 * cm, f"Page {document.page}")
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.7 * cm,
        title="Rapport TP1 — Déploiement IA sur CPU et GPU",
        author="",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    rows = load_rows()
    figures = generate_figures(rows)
    build_pdf(rows, figures)
    print(f"Generated {len(figures)} figures and {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
