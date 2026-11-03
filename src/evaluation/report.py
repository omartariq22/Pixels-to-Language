"""Build the report from the saved experiment results."""
import json
from pathlib import Path
from xml.sax.saxutils import escape


def write_report(root):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    root = Path(root)
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    members = [
        ("Omar Tarek Mosaad", "23p0278"),
        ("Hesham Mohamed", "23p0259"),
        ("Ahmed Mohammed", "23p0035"),
        ("Aly Attia", "23p0078"),
    ]
    scores, selection = read("scores.json"), read("selection.json")
    import mlflow
    if Path("outputs/mlflow.db").exists():
        mlflow.set_tracking_uri("sqlite:///outputs/mlflow.db")
        experiment = mlflow.get_experiment_by_name("milestone1")
        if experiment is not None:
            mlflow.search_runs([experiment.experiment_id]).to_csv(root / "tracking_runs.csv", index=False)
    summary, audit = read("eda/summary.json"), read("eda/audit.json")
    tuning = read("tuning/comparison.json")
    search = read("scratch/config.json")["tuning"]
    search_description = "; ".join(f"{method}: {values['trials']} trials, best validation accuracy "
                                    f"{values['best_val_accuracy']:.2%}, total trial time {values['seconds']:.1f}s"
                                    for method, values in tuning.items())
    from src.visualization.plots import plot_model_comparison
    plot_model_comparison({name: {key: values[key] for key in ("accuracy", "precision", "recall", "f1")}
                           for name, values in scores.items()}, str(root / "model_comparison.png"))
    distribution = summary["train_class_distribution"]
    caption_stats = summary["train_captions"]
    image_stats = summary["train_image_sizes"]
    splits = read("scratch/splits.json")
    experiment_lines = []
    for name in scores:
        configuration = read(f"{name}/config.json")
        run = read(f"{name}/run_summary.json")
        experiment_lines.append(f"{name}: resolution={configuration['data']['img_size']}, "
                                f"batch={configuration['data']['batch_size']}, lr={configuration['training']['lr']}, "
                                f"weight_decay={configuration['training'].get('weight_decay', 0.0001)}, "
                                f"epochs={run['epochs']}, validation accuracy={run['best_val_accuracy']:.4f}, "
                                f"runtime={run['seconds']:.1f}s, device={run['device']}.")
    sections = [
        ("Introduction and split", "Milestone 1 covers CUB-200-2011 classification and visual encoder training. "
         "CUB provides both species labels and captions, so it can also support the two later tasks without switching datasets. "
         "Official training images are stratified into training and validation with seed 42. "
         f"After duplicate removal there are {len(splits['train_indices'])} training and {len(splits['val_indices'])} validation images. "
         "The official test split is held out from optimization and tuning. All 200 species are retained."),
        ("EDA findings", f"Training has {distribution['num_classes']} classes, with {distribution['min_count']} to "
         f"{distribution['max_count']} images per class. Image widths range from {image_stats['width_min']} to "
         f"{image_stats['width_max']} pixels; heights range from {image_stats['height_min']} to {image_stats['height_max']}. "
         f"There are {caption_stats['total_captions']} training captions, averaging {caption_stats['caption_length_words_mean']:.2f} words; "
         f"the whitespace-token vocabulary has {caption_stats['vocabulary_size']} entries. "
         "Small per-class sample counts motivate transfer learning and conservative augmentation. "
         "Variable aspect ratios motivate aspect-preserving resize. Figures and complete statistics are in eda/."),
        ("Data and caption preprocessing", "Images are converted to RGB. Resizing preserves aspect ratio. "
         "Training uses random crops, horizontal flips, mild rotation and color jitter; evaluation uses deterministic center crops. "
         "ImageNet normalization is used. Caption descriptions are split into lines, normalized with NFKC, stripped, and whitespace collapsed. "
         "Original spelling and case are retained. Rare words are exported for manual typo review; no automatic spelling correction is applied. "
         "For example, the first training image includes the noisy phrase 'making a poodle'; it is flagged for interpretation rather than silently rewritten. "
         f"Content duplicate pairs: {len(audit['content_duplicates'])}; decoding errors: {len(audit['corrupted'])}. "
         "Repeated exact image copies within the training split are excluded before train/validation splitting; "
         "the cleaning manifest records their filenames. Other quality flags are retained for review. "
         "The official test set is unchanged. See audit.json and cleaning.json for details."),
        ("Models", "The scratch encoder has five Conv-BatchNorm-ReLU-MaxPool blocks with channels 64, 128, 256, 512, 512, "
         "global average pooling, and a multilayer classification head. It starts from random weights. "
         "The transfer baseline uses torchvision ResNet-18 with ImageNet pretrained weights and a new 200-class head, fine-tuned end to end. "
         "Spatial features remain available for downstream colorization; encoder weights are exported."),
        ("Experiments and tracking", "Each run saves its exact configuration, split identifiers, best validation checkpoint, encoder, epoch history, "
         "runtime and curves. MLflow records parameters, metrics and artifact references in outputs/mlflow.db. "
         "tracking_runs.csv exports the tracking-tool run table, including statuses for interrupted attempts. "
         "Grid Search and seeded log-uniform Random Search receive equal trial and epoch budgets. "
         "The selected scratch configuration is trained for the full configured budget. "
         f"Search results: {search_description}."),
        ("Hyperparameter search spaces", f"Grid learning rates: {search['grid']['lr']}; "
         f"batch sizes: {search['grid']['batch_size']}; weight decay: {search['grid']['weight_decay']}. "
         f"Random Search samples learning rates log-uniformly between {search['random']['lr'][0]} and {search['random']['lr'][1]}. "
         f"Its batch choices are {search['random']['batch_size']} and weight-decay range is {search['random']['weight_decay']}. "
         f"Each trial trains for {search['tuning_epochs']} epoch(s). In this small budget, only the learning rate varies; "
         "batch size and weight decay are held constant. A one-image validation difference is not strong evidence that one method is better."),
        ("Run settings and validation results", " ".join(experiment_lines)),
        ("Metrics and selection", "Accuracy is the fraction of correct predictions. Macro precision averages class precision; "
         "macro recall averages the fraction recovered per class; macro F1 averages each class's precision-recall harmonic mean. "
         "Every class contributes equally to macro metrics. Confusion matrices show common species confusions. "
         f"The selected model is {selection['selected']}, selected using validation accuracy, not test performance."),
        ("Result interpretation", f"The scratch baseline test accuracy is {scores['scratch']['accuracy']:.2%}; "
         f"the transferred model achieves {scores['transfer']['accuracy']:.2%}; "
         f"the tuned scratch model achieves {scores['scratch_tuned']['accuracy']:.2%}. "
         "Uniform random guessing over 200 classes would have expected accuracy 0.5%. "
         "The short training budget limits conclusions about the ultimate quality of the scratch architecture. "
         "Search results compare early learning behavior, and are not a guarantee of the best converged configuration."),
        ("Explainability", "Grad-CAM weights spatial activations by averaged gradients of the predicted class score. "
         "The saved figures include correctly and incorrectly classified test examples for each model. "
         "Heatmaps are overlaid on the actual evaluation crop so spatial alignment is preserved. "
         "The examples are used to compare responses over the bird and its surroundings; localization alone does not explain a species decision."),
        ("Limitations and benchmarking", "Five epochs at 128px resolution left the scratch models undertrained: their losses were still falling. "
         "One-epoch search trials provide noisy rankings, and a single seed does not quantify variance. "
         "The pretrained baseline provides an open-source architecture comparison under the same splits and metrics, "
         "but no independent published CUB score has been verified or claimed. "
         "Caption anomaly flags and rare words still require human interpretation. "
         "Colorization and caption generation belong to Milestone 2."),
        ("Reproduction", "README.md lists setup and exact training and inference commands. "
         "Configurations, split lists and logs are saved alongside the results."),
        ("References", "Course project brief: From Pixels to Language, CSE485/CSE488. "
         "CUB-200-2011: https://www.vision.caltech.edu/datasets/cub_200_2011/ . "
         "Caption datasets: Multimodal-Fatima/CUB_train and CUB_test on Hugging Face. "
         "ResNet: He et al., Deep Residual Learning for Image Recognition (2016); torchvision implementation. "
         "Grad-CAM: Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization (2017)."),
    ]
    notes_path = root / "gradcam_notes.json"
    if notes_path.exists():
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        position = next(i for i, (title, _) in enumerate(sections) if title == "Limitations and benchmarking")
        sections.insert(position, ("Observed Grad-CAM examples", " ".join(f"{name}: {note}" for name, note in notes.items())))
    table = [["Model", "Test accuracy", "Macro precision", "Macro recall", "Macro F1"]]
    names = {"scratch": "Scratch CNN", "transfer": "ResNet-18", "scratch_tuned": "Tuned CNN"}
    for name, values in scores.items():
        table.append([names.get(name, name)] + [f"{values[key]:.2%}" for key in ("accuracy", "precision", "recall", "f1")])
    markdown = ["# Milestone 1 results", "", "| " + " | ".join(table[0]) + " |", "|---|---|---|---|---|"]
    markdown += ["| " + " | ".join(row) + " |" for row in table[1:]]
    for title, body in sections:
        markdown += ["", f"## {title}", "", body]
    (root / "REPORT.md").write_text("\n".join(markdown), encoding="utf-8")
    styles = getSampleStyleSheet()
    styles["Heading1"].keepWithNext = True
    styles["Heading2"].keepWithNext = True
    story = [Paragraph("Milestone 1: From Pixels to Language", styles["Title"]), Spacer(1, 12)]
    story += [Paragraph("Team 27", styles["Heading2"]), Spacer(1, 8)]
    for name, student_id in members:
        story.append(Paragraph(escape(f"{name} - {student_id}"), styles["BodyText"]))
    story.append(Spacer(1, 12))
    result_table = Table(table, repeatRows=1, colWidths=[100, 80, 90, 80, 70])
    result_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
                                     ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                                     ("FONTSIZE", (0, 0), (-1, -1), 8),
                                     ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [result_table, Spacer(1, 12)]
    story += [Image(str(root / "model_comparison.png"), width=500, height=300), Spacer(1, 8)]
    for title, body in sections:
        story += [Paragraph(escape(title), styles["Heading2"]), Paragraph(escape(body), styles["BodyText"]), Spacer(1, 8)]
    eda_figures = [root / "eda/train" / name for name in
                   ("image_sizes.png", "caption_analysis.png", "augmentation_examples.png")]
    if any(figure.exists() for figure in eda_figures):
        story += [PageBreak(), Paragraph("Data analysis and augmentation", styles["Heading1"])]
        for figure in eda_figures:
            if figure.exists():
                from PIL import Image as PILImage
                with PILImage.open(figure) as img:
                    width, height = img.size
                story += [Image(str(figure), width=500, height=500 * height / width), Spacer(1, 8)]
    for name in scores:
        story += [PageBreak(), Paragraph(f"{name}: training and explainability", styles["Heading1"])]
        for figure in (root / name / "training_curves.png", root / name / "gradcam/gradcam_summary.png"):
            if figure.exists():
                from PIL import Image as PILImage
                with PILImage.open(figure) as img:
                    width, height = img.size
                scaled_height = min(300, 500 * height / width)
                story += [Image(str(figure), width=scaled_height * width / height, height=scaled_height), Spacer(1, 8)]
    def page_number(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(36, 18, "Milestone 1 | From Pixels to Language")
        canvas.drawRightString(document.pagesize[0] - 36, 18, str(document.page))
        canvas.restoreState()
    SimpleDocTemplate(str(root / "REPORT.pdf"), rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36).build(
        story, onFirstPage=page_number, onLaterPages=page_number)
    return root / "REPORT.pdf"
