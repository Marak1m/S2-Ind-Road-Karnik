# Final approach: Indian Sentinel-2 road extraction, optimised for pixel Jaccard

This plan reconciles the two independent deep-research reports into one decision and one execution path. Where the reports agreed, treat it as high-confidence. Where they diverged, I've kept the better-supported half from each.

---

## Where the two reports agree (high-confidence, do this)

1. **Retire SAMRoad++ as your primary segmenter.** Research code, no official weights, no `config/` dir, 16 open issues including reproducibility complaints, trained on 1 m VHR with 256-px positional embeddings baked in. Wrong tool for 2.5 m / 10 m Sentinel-2 evaluated on pixel IoU.
2. **Use the Karnik et al. *Sentinel-2 Roads Dataset* (India)** as your fine-tuning core. Zenodo 15765738, 5,634 tiles, 7 Indian regions, RGB+NIR at 10 m, OSM-derived masks, CC BY 4.0.
3. **Use a standard PyTorch segmentation model.** Both reports landed on U-Net-family or SegFormer with ImageNet-pretrained encoders. `segmentation_models_pytorch` (SMP) is the cleanest packaging — `pip install`, MIT, `in_channels` is a parameter so 4-band or 10-band Sentinel-2 is one line.
4. **Keep the two-stage pipeline.** Segmentation → threshold → skeletonise → vectorise. Don't replace it with a graph model. At Sentinel-2 resolution the segmentation IS the bottleneck; graph machinery adds nothing to pixel Jaccard.
5. **Realistic IoU target after fine-tuning: 0.45–0.65.** Both reports converge here. Karnik's vanilla baselines give F1 ≈ 0.41–0.51 (IoU ≈ 0.27–0.34); modest tuning + augmentation + a stronger encoder should add 0.10–0.20 absolute IoU over Karnik's published numbers.
6. **Three confounders to ablate**: RGB vs RGB+NIR (vs full 10-band); raw vs CLAHE-enhanced; 10 m native vs sen2sr 2.5 m. Don't assume the SR step helps until you measure it.
7. **OSM completeness is your hidden risk.** In rural India, GT itself has holes — your test IoU partly measures "agreement with OSM," not "road accuracy." Hand-audit your test split.

## Where the reports diverged, and what to keep from each

| Point | Report A (mine) | Report B (yours) | What to do |
|---|---|---|---|
| Best Karnik baseline | D-LinkNet F1 0.49 | CADUNet F1 0.5092 | Use CADUNet or Deep Residual U-Net as the architecture to beat, since Karnik themselves benchmarked these |
| Modern alternative arch | ConvNeXt / MaxViT in SMP | SegFormer-B1 | Run both as a small bake-off; SegFormer wins on DeepGlobe but ConvNeXt is more sample-efficient on small datasets |
| Pretraining strategy | ImageNet-pretrained encoder is enough | OpenSentinelMap as S-2-native pretraining | Start with ImageNet (5 min); if results plateau, try Sentinel-2 SSL backbones from `torchgeo` (SSL4EO, SatMAE) |
| Mumbai-specific data | SpaceNet 5 has Mumbai at 0.3 m | not mentioned | Optional phase 2: teacher-student with SpaceNet 5 Mumbai → S-2 student. Skip for now |
| What to do with SAMRoad++ | Retire | Reserve as optional graph extractor for VHR future work | Retire for this project; if you ever do VHR work later, revisit `htcr/sam_road` (the cleaner predecessor) not SAMRoad++ |

---

## The unified plan: 4 weeks, decision-gated

### Week 1 — Stand up the baseline (decision gate)

```bash
pip install segmentation-models-pytorch torchgeo rasterio shapely \
            albumentations pytorch-lightning torchmetrics

mkdir -p data && cd data
wget https://zenodo.org/records/15765738/files/images_tif.zip
wget https://zenodo.org/records/15765738/files/masks_tif.zip
wget https://zenodo.org/records/15765738/files/images_enhanced_png.zip
unzip '*.zip'
```

Train a vanilla **U-Net + ResNet-34** on Karnik (4-channel B4/B3/B2/B8, 256×256, 50 epochs, Adam lr=3e-4, BCE+Dice loss, 80/10/10 split matching the paper). Evaluate test-set IoU.

**Decision gate**: did you reproduce Karnik's F1 ≈ 0.49 (IoU ≈ 0.32)?
- **Yes** → proceed to Week 2.
- **No, much lower** → bug in your dataloader (most likely cause: wrong band order or wrong reflectance scaling). Fix before anything else.
- **No, much higher** → you're double-counting (e.g., evaluating on training tiles). Verify the split.

### Week 2 — Squeeze IoU (the part that targets your evaluation)

This is where you go from Karnik's 0.49 F1 to a defensible 0.55–0.65 IoU. **Every item below is specifically chosen because it moves the Jaccard metric, not pixel accuracy.**

1. **Switch loss to Lovász-Hinge or Jaccard loss directly.** BCE optimises pixel-correctness, which is misleading at 1–2% road density. Lovász is a smooth surrogate for IoU itself. SMP has it built in: `smp.losses.LovaszLoss(mode='binary')`. Combine 0.5·BCE + 0.5·Lovász for stability — pure Lovász can be unstable in early epochs.
2. **Sweep the threshold on validation.** The IoU-optimal threshold for sparse road masks is almost never 0.5 — it's typically 0.30–0.40. Run a sweep from 0.10 to 0.90 in 0.05 steps on the val set; pick the threshold that maximises IoU; report test IoU at that frozen threshold. Easy +0.03–0.05 IoU.
3. **Test-time augmentation (TTA).** Run inference on the original + 3 rotations + horizontal flip + vertical flip = 8 predictions, average the probability maps before thresholding. Standard +0.02–0.04 IoU on segmentation, more on thin objects like roads.
4. **Match the GT mask convention exactly.** You said your GT is polygon (not centerline). Confirm the polygon width: are roads buffered to a fixed width (e.g., 10 m) or to OSM `width` tags? Train your masks at the **same buffer width** as the eval GT. A 10-m vs 5-m buffer mismatch costs you 0.10+ IoU even if the model is perfect, because the prediction width itself becomes the error.
5. **Class balancing.** Roads are ~1–5% of pixels in Sentinel-2 tiles. Either use a positive class weight in BCE (`pos_weight=10–20`) or use Focal Loss with γ=2. Karnik baseline didn't do this — partly why their numbers are low.
6. **Augmentation that preserves road geometry.** Random rotations (any angle, not just 90°), horizontal/vertical flips, small affine shifts. **Avoid** heavy colour jitter (road radiometry IS the signal), elastic deformations (warps thin objects badly), and aggressive cutout/mixup (cuts roads in half).
7. **Boundary-aware refinement.** Add a small boundary loss term (`boundary_loss = smp.losses.SoftBCEWithLogitsLoss()` applied to a Sobel-edge of GT vs prediction) with weight 0.1. Helps the model produce sharp polygon edges that match GT polygons rather than blurry centerlines.

Expected after Week 2: validation IoU ~0.50–0.55 on Karnik. If you're below 0.45, something is wrong; debug before adding more complexity.

### Week 3 — Architecture and input ablation

Run the three ablations both reports flagged. Use the same Week 2 training recipe for fairness.

| Variant | Architecture | Input | Resolution | Expected IoU |
|---|---|---|---|---|
| A (baseline) | U-Net ResNet-34 | RGB + NIR | 10 m native | 0.50–0.55 |
| B | U-Net ConvNeXt-tiny | RGB + NIR | 10 m native | 0.53–0.58 |
| C | SegFormer-B1 | RGB + NIR | 10 m native | 0.53–0.60 |
| D | U-Net ConvNeXt-tiny | All 10 bands | 10 m native | 0.55–0.62 |
| E | U-Net ConvNeXt-tiny | RGB | 2.5 m sen2sr | 0.50–0.62 (high variance) |
| F | U-Net ConvNeXt-tiny | RGB+NIR enhanced (CLAHE+γ) | 10 m | 0.52–0.57 |

Pick the winner on val IoU. The two reports' priors:
- **Variant D most likely wins** because SWIR (B11/B12) genuinely helps on dirt roads in monsoon scenes — water on a dirt road has a distinctive SWIR signature. Neither report verified this on Indian data, but it's the highest-leverage hypothesis.
- **Variant E (sen2sr) is a wildcard.** SR-induced artefacts can correlate with road-like features and inflate or destroy IoU unpredictably. If you go this route, validate the SR output with `opensr-test` first; check that the SR model isn't hallucinating linear features in your AOIs.

### Week 4 — Top-up labelling and final fine-tune

Karnik covers Bengaluru, Delhi, Lucknow, Pune, Warangal, Nagpur, Gujarat. If your real evaluation AOIs are different (especially if you said Mumbai is a target), label 200–500 of your own tiles using OSM lines + the same rasterisation algorithm Karnik used (their §4.1.2). Fine-tune the Week 3 winner on Karnik+yours. Hand-audit at least the test split for OSM holes.

**Final expected test IoU on your real Indian AOIs: 0.55–0.65.** Above 0.70 is unlikely without either (a) much more labelled data, (b) a teacher-student approach using SpaceNet 5 Mumbai + 32-frame S-2 stacks à la Sirko et al., or (c) accepting that OSM noise is the ceiling on the metric itself.

---

## What you keep, what you drop, what you don't change

| Component | Action |
|---|---|
| Sentinel-2 L2A `.SAFE` ingest from GEE | **Keep** |
| sen2sr super-resolution to 2.5 m | **Make optional** — Variant E in Week 3 decides if it's net positive. Default off until proven. |
| SAMRoad++ inference | **Drop** |
| `samroadplus_config.yaml` cribbed glue, the `sam/` submodule, all 256-px positional-embedding workarounds | **Drop** |
| `pytorch-lightning`, `wandb`, `addict` (SAMRoad++ deps) | Keep PL (you'll use it for the new training loop), drop the rest |
| Threshold + skeletonise + vectorise to GeoJSON/Shapefile | **Keep** — but tune the threshold per Week 2 step 2 |
| 256×256 tiling | **Keep** — matches Karnik dataset, easy stride-overlap stitching |

---

## Stop-the-line conditions

Bail out of this plan and call it a research problem (not an engineering one) if any of:

1. **Week 1 baseline can't reproduce Karnik's F1 ≈ 0.49.** Means the dataset, your dataloader, or your evaluation has a problem more fundamental than model choice.
2. **Week 2 tuning doesn't add ≥0.05 IoU over Week 1.** Means your data or eval has noise that no model improvement can overcome — investigate label quality before more modelling.
3. **Week 3 best ablation is below 0.50 IoU on val.** Likely means OSM mask noise on the Karnik dataset itself is your ceiling. Either label cleaner GT or accept the ceiling.
4. **Sen2sr (Variant E) measurably hurts IoU.** Drop it permanently; the SR step was speculative anyway. Simpler pipeline, same accuracy.

---

## Things both reports flagged that you should not forget

- **The Karnik baseline numbers are low partly because Karnik et al. didn't tune.** No augmentation, no class balancing, no LR scheduler beyond ReduceLROnPlateau, no Lovász loss, threshold left at 0.5. You're not competing against the literature ceiling, you're competing against an under-tuned reference.
- **Sentinel-2 native 10 m has a hard physical limit on narrow roads.** Roads <10 m wide are sub-pixel; OSM has them, the imagery doesn't. This is a labelling problem, not a model problem.
- **License watch.** SMP is MIT; Karnik is CC BY 4.0 on Zenodo (the journal article said CC BY-NC — Zenodo is canonical, but cite both); SpaceNet is CC BY-SA 4.0; DeepGlobe needs sign-up.
- **You only need ~$50–200 of GPU time.** Single 16 GB card (T4, A10, 4090, etc.) handles all of Weeks 1–4. ~6–10 h of total training time across all variants. This is a one-week project compute-wise.

---

## Concrete first command to run after this document

```bash
mkdir road-extraction-india && cd road-extraction-india
python -m venv .venv && source .venv/bin/activate
pip install segmentation-models-pytorch torchgeo rasterio shapely \
            albumentations pytorch-lightning torchmetrics

# Get the data (3.6 GB)
mkdir -p data && cd data
for f in images_tif.zip masks_tif.zip; do
    wget "https://zenodo.org/records/15765738/files/$f"
    unzip "$f"
done
cd ..
```

That's the entire setup. From here, write a 60-line PyTorch Lightning training script using `smp.Unet(encoder_name='resnet34', in_channels=4, classes=1)` and `smp.losses.LovaszLoss(mode='binary')` plus the threshold sweep at validation time. The Week 1 IoU number you get from that single experiment is the only thing that should drive the rest of the plan.
