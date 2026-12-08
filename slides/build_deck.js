// Built an EARLIER DRAFT of the talk; the final deck is slides/RGB-D_Scene_talk.pptx. Running this overwrites it. Run from the repo root:
//   NODE_PATH=<dir with pptxgenjs> node slides/build_deck.js
// Images come from slides/assets (made from results/ and paper/fig). Numbers match the paper.
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const A = (f) => path.join(__dirname, "assets", f);
const REPO = "github.com/csgomez25/instance-aware-depth";
const MEMBERS = "Christian Gomez, Shrihan Dash, Sugarragchaa Tsevlee";

const THEME = {
  name: "RGB-D Scene",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "14213D", lt2: "F2F5F9",
    accent1: "257DE0", accent2: "F47230", accent3: "0F9D8A", accent4: "E63946",
    accent5: "6B7280", accent6: "F2A600", hlink: "257DE0", folHlink: "6B7280",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Instance-Aware Depth for Single-Image Indoor 3D Scene Parsing";
pres.author = "Team RGB-D Scene";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.4, w: 8.8, h: 1.3, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.85, w: 8.8, h: 1.0, fontSize: 18,
      color: "CADCFC", valign: "top", margin: 0 }, text: "Subtitle" } },
  ],
});
pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: HEX.lt1 },
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent5 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 30, bold: true,
      color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "Title" } },
  ],
});

// ---------- helpers ----------
const text = (slide, t, o) => slide.addText(t, { isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...o });
const card = (slide, x, y, w, h, name, fill = C.background2) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
const circle = (slide, x, y, d, label, fill, name) => {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name });
  text(slide, label, { x, y, w: d, h: d, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
};
const image = (slide, f, x, y, w, h, name, rounded = true) =>
  slide.addImage({ path: A(f), x, y, w, h, rounding: false, objectName: name,
    sizing: { type: "cover", w, h } });
const light = (title, section) => { const s = pres.addSlide({ masterName: "LIGHT", sectionTitle: section }); s.addText(title, { placeholder: "title" }); return s; };
const dark = (title, sub, section) => { const s = pres.addSlide({ masterName: "DARK", sectionTitle: section }); s.addText(title, { placeholder: "title" }); if (sub) s.addText(sub, { placeholder: "body" }); return s; };
const stat = (slide, x, y, w, big, label, color, name, size = 24) => {
  card(slide, x, y, w, 1.45, name);
  text(slide, big, { x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.65, fontSize: size, bold: true, color, fit: "none" });
  text(slide, label, { x: x + 0.25, y: y + 0.85, w: w - 0.5, h: 0.5, fontSize: 14, color: C.text1 });
};

// ---------- 1. title ----------
pres.addSection({ title: "Intro" });
let s = dark("Sharper 3D from One Photo", "Instance-aware depth for single-image indoor 3D scene parsing", "Intro");
text(s, MEMBERS, { x: 0.6, y: 3.75, w: 8.8, h: 0.4, fontSize: 16, color: C.background1, bold: true });
text(s, "Team RGB-D Scene, ECE 4990 Computer Vision, Fall 2026", { x: 0.6, y: 4.2, w: 8.8, h: 0.35, fontSize: 14, color: "CADCFC" });
text(s, REPO, { x: 0.6, y: 4.65, w: 8.8, h: 0.35, fontSize: 14, color: HEX.accent6, hyperlink: { url: "https://" + REPO } });
s.addNotes("Hi, we are team RGB-D Scene. Our project takes one ordinary photo of a room and turns it into a clean 3D scene. Everything is on the GitHub link here: code, results and models.");

// ---------- 2. pipeline ----------
s = light("One photo in, a 3D room out", "Intro");
const steps = [["photo_000920.jpg", "1  Photo (RGB)"], ["depth_000920.jpg", "2  Predicted depth (D)"], ["view3d_000920.jpg", "3  3D point cloud"]];
steps.forEach(([f, label], i) => {
  const x = 0.5 + i * 3.1;
  image(s, f, x, 1.35, 2.8, 2.1, "step" + i);
  text(s, label, { x, y: 3.55, w: 2.8, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.83, y: 2.25, w: 0.24, h: 0.3, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: "arrow" + i });
});
text(s, "A depth network guesses how far away every pixel is. Pushing each pixel out to that distance gives a 3D model of the room. No depth sensor needed.",
  { x: 0.5, y: 4.15, w: 8.6, h: 0.8, fontSize: 16 });
s.addNotes("The pipeline: a photo goes into a depth network, which predicts a distance for every pixel. Using the camera's focal length, we push each pixel out along its viewing ray to that distance, and we get a 3D point cloud. RGB plus D is where our team name comes from.");

// ---------- 3. problem ----------
pres.addSection({ title: "Problem" });
s = light("The problem: flying pixels", "Problem");
image(s, "problem.jpg", 0.5, 1.25, 5.2, 3.9, "problem");
card(s, 6.0, 1.25, 3.5, 3.9, "problemCard");
text(s, [
  { text: "Red points float in the air", options: { bold: true, color: C.accent4, breakLine: true } },
  { text: "between the bed and the floor.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "At an object's edge the network is unsure: near or far? It guesses in between, so the point lands in empty space.", options: {} },
], { x: 6.25, y: 1.5, w: 3.0, h: 3.4, fontSize: 16 });
s.addNotes("Here is the same kind of room seen from a rotated camera. The red points are flying pixels. At the edge of the bed the network can't decide if a pixel belongs to the bed or to the floor behind it, so it predicts a value in between, and in 3D that pixel hangs in mid-air. Normal depth metrics barely notice these pixels, but in 3D they are the most visible error.");

// ---------- 4. fine-tuning makes it worse ----------
s = light("Fine-tuning fixes depth, but hurts edges", "Problem");
text(s, "Depth Anything V2 fine-tuned on NYU (the standard way):", { x: 0.5, y: 1.25, w: 9, h: 0.4, fontSize: 16 });
stat(s, 0.5, 1.85, 2.85, "0.186 to 0.092", "depth error halved", C.accent3, "s1");
stat(s, 3.575, 1.85, 2.85, "0.175 to 0.111", "edge accuracy (boundary F1) drops", C.accent4, "s2");
stat(s, 6.65, 1.85, 2.85, "49% to 60%", "flying pixels increase", C.accent4, "s3");
text(s, [
  { text: "Why? ", options: { bold: true } },
  { text: "NYU's training depth has its holes filled in by smoothing, and the holes sit right on object edges. So the model learns soft edges exactly where depth should jump.", options: {} },
], { x: 0.5, y: 3.6, w: 9, h: 1.0, fontSize: 16 });
s.addNotes("Our starting point is Depth Anything V2, a state-of-the-art depth model. The standard recipe is to fine-tune it on the target data, NYU Depth V2. That halves the depth error, but it makes edges worse: boundary F1 drops and flying pixels go from 49 to 60 percent. One reason: NYU's dense depth was made by filling Kinect holes with smooth inpainting, and those holes are mostly along object edges.");

// ---------- 5. idea ----------
pres.addSection({ title: "Method" });
s = light("Our idea: let object outlines teach the edges", "Method");
const idea = [
  ["1", "Find objects", "YOLO11 draws an outline (mask) around every object in the training photo."],
  ["2", "Compare the jump", "Across each outline, compare the network's depth jump with the jump the real sensor measured."],
  ["3", "Penalise the gap", "Add this as an extra loss term during fine-tuning. Nothing changes when the model is used."],
];
idea.forEach(([n, head, body], i) => {
  const x = 0.5 + i * 3.1;
  card(s, x, 1.3, 2.8, 3.0, "idea" + i);
  circle(s, x + 0.25, 1.55, 0.55, n, i === 2 ? HEX.accent2 : HEX.accent1, "ideaNum" + i);
  text(s, head, { x: x + 0.25, y: 2.25, w: 2.3, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  text(s, body, { x: x + 0.25, y: 2.75, w: 2.3, h: 1.45, fontSize: 14 });
});
text(s, "Masks are only needed for training: the final model is exactly as fast as the original.", { x: 0.5, y: 4.5, w: 9, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
s.addNotes("Our idea: object outlines tell us where depth is allowed to jump. During training we run YOLO11 to get instance masks. Across each mask boundary, we compare the depth jump the network predicts with the jump the Kinect actually measured, and we add the difference to the loss. At test time we don't need masks at all, so the model runs exactly as fast as the baseline.");

// ---------- 6. how the loss works ----------
s = light("How the edge loss works", "Method");
const depths = [1.2, 1.2, 1.2, 1.2, 3.0, 3.0, 3.0, 3.0];
depths.forEach((d, i) => {
  const near = d < 2;
  s.addShape(pres.shapes.RECTANGLE, { x: 0.7 + i * 0.55, y: 1.6, w: 0.5, h: 0.5, fill: { color: near ? HEX.accent2 : HEX.accent1 },
    line: { color: HEX.lt1, width: 1 }, objectName: "px" + i });
  text(s, d.toFixed(1), { x: 0.7 + i * 0.55, y: 1.6, w: 0.5, h: 0.5, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
});
s.addShape(pres.shapes.LINE, { x: 2.9, y: 1.35, w: 0, h: 1.0, line: { color: HEX.dk1, width: 2, dashType: "dash" }, objectName: "edge" });
text(s, "chair (1.2 m)", { x: 0.7, y: 1.2, w: 2.1, h: 0.3, fontSize: 12, color: C.text1 });
text(s, "wall (3.0 m)", { x: 3.0, y: 1.2, w: 2.1, h: 0.3, fontSize: 12, color: C.text1, align: "right" });
text(s, "object outline from YOLO", { x: 2.0, y: 2.4, w: 1.8, h: 0.3, fontSize: 11, color: C.accent5, align: "center" });
card(s, 0.5, 2.95, 4.6, 1.9, "formula");
text(s, [
  { text: "loss = | predicted jump − measured jump |", options: { bold: true, color: C.text2, fontSize: 16, breakLine: true } },
  { text: "for pixel pairs 1, 3 and 6 pixels apart that sit on opposite sides of an outline", options: { fontSize: 14 } },
], { x: 0.75, y: 3.15, w: 4.1, h: 1.5, fontSize: 18 });
const rules = [
  ["Real sensor pixels only", "never learns from the smoothed, filled-in depth"],
  ["Ignores overall scale", "only shapes the edges; doesn't fight the main loss"],
  ["Copies the real jump", "a picture on a wall has no jump, so none is forced"],
];
rules.forEach(([h, b], i) => {
  const y = 1.25 + i * 1.22;
  circle(s, 5.55, y + 0.05, 0.45, "✓", HEX.accent3, "ruleIcon" + i);
  text(s, h, { x: 6.15, y, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  text(s, b, { x: 6.15, y: y + 0.4, w: 3.4, h: 0.6, fontSize: 14 });
});
s.addNotes("Concretely: take pairs of pixels 1, 3 and 6 pixels apart that lie on opposite sides of a mask outline, like this chair pixel and this wall pixel. The loss is the absolute difference between the predicted log-depth jump and the measured log-depth jump. Three design choices: we only use pixels where the raw Kinect depth exists, never the filled-in values; the term is scale-invariant, so it only shapes edges and doesn't fight the main SiLog loss over the overall scale; and because it copies the measured jump, a mask edge with no depth jump, like a picture on a wall, isn't forced to jump.");

// ---------- 7. experiment ----------
pres.addSection({ title: "Experiments" });
s = light("A fair experiment", "Experiments");
const setup = [
  ["Model", "Depth Anything V2 Small (metric, 25M parameters)"],
  ["Training data", "NYU Depth V2: 703 train, 92 validation, 654 test images"],
  ["Control vs method", "identical training; the only difference is the edge loss"],
  ["Repeats", "3 random seeds each, results as mean ± spread"],
  ["Never seen in training", "iBims-1 and DIODE (laser-scanned rooms), TUM RGB-D videos"],
];
setup.forEach(([h, b], i) => {
  const y = 1.25 + i * 0.75;
  card(s, 0.5, y, 9.0, 0.62, "setup" + i, i % 2 ? C.background1 : C.background2);
  text(s, h, { x: 0.75, y: y + 0.13, w: 2.6, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  text(s, b, { x: 3.4, y: y + 0.13, w: 5.9, h: 0.4, fontSize: 16 });
});
s.addNotes("To make the comparison fair, the control and our method are trained identically: same model, data, hyperparameters and seeds, and the only difference is the edge loss. We repeat each with 3 seeds. All tuning is done on a validation split from different scenes; the test set was used once at the end. We also test on two datasets never used in training, iBims-1 and DIODE, and on TUM RGB-D videos.");

// ---------- 8. metrics ----------
s = light("How we measure", "Experiments");
const metrics = [
  ["Depth error", "AbsRel", "On average, how far off is each pixel? (0.09 = 9%)", "lower is better", HEX.accent3],
  ["Edge accuracy", "Boundary F1", "Are the depth edges found in the right places?", "higher is better", HEX.accent1],
  ["Flying pixels", "flying %", "Of the pixels at depth edges, how many float in the gap?", "lower is better", HEX.accent4],
];
metrics.forEach(([h, short, b, dir, col], i) => {
  const x = 0.5 + i * 3.1;
  card(s, x, 1.3, 2.8, 3.3, "metric" + i);
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.55, w: 0.45, h: 0.45, fill: { color: col }, line: { color: col }, objectName: "metricDot" + i });
  text(s, h, { x: x + 0.25, y: 2.15, w: 2.3, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  text(s, short, { x: x + 0.25, y: 2.6, w: 2.3, h: 0.35, fontSize: 14, italic: true, color: C.accent5 });
  text(s, b, { x: x + 0.25, y: 3.0, w: 2.3, h: 1.0, fontSize: 14 });
  text(s, dir, { x: x + 0.25, y: 4.1, w: 2.3, h: 0.35, fontSize: 12, bold: true, color: C.accent5 });
});
s.addNotes("We use three kinds of metrics. AbsRel is the standard depth error, the average relative error per pixel. Boundary F1, from the Depth Pro paper, checks whether depth edges are in the right places. Flying pixels is the fraction of pixels near a real depth edge whose prediction falls in the gap between the near and far surface: exactly the points that float in 3D. Boundary F1 and flying ignore overall scale.");

// ---------- 9. tuning ----------
s = light("Tuning: how strong should the edge loss be?", "Experiments");
s.addChart(pres.charts.LINE, [{ name: "Flying pixels (%)", labels: ["0", "0.25", "0.5", "1", "2"], values: [58.8, 57.4, 55.3, 55.6, 54.6] }], {
  x: 0.5, y: 1.25, w: 5.4, h: 3.6, chartColors: [HEX.accent1], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 9,
  showTitle: true, title: "Flying pixels (%) vs edge-loss weight λ", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0.0", dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valAxisMinVal: 53, valAxisMaxVal: 60,
  valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
  showCatAxisTitle: true, catAxisTitle: "λ (0 = control)", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.accent5,
  objectName: "lambdaChart",
});
card(s, 6.2, 1.25, 3.3, 3.6, "tuneCard");
text(s, [
  { text: "We picked λ = 1", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "middle of the flat region; depth error moves only 0.001", options: { fontSize: 14, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Learning rate and batch size", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "9 combinations tested; the official 5e-6 with batch 4 was best", options: { fontSize: 14 } },
], { x: 6.45, y: 1.5, w: 2.85, h: 3.2, fontSize: 16 });
s.addNotes("Hyperparameter analysis. The main knob is lambda, the weight of the edge loss. Going from 0 to 2, flying pixels fall steadily from 58.8 to 54.6 percent while the depth error moves by only 0.001. We picked lambda 1, in the middle of the plateau, before touching the test set. We also swept learning rate times batch size, 3 by 3: the official learning rate of 5e-6 with batch 4 or 8 was best, and no setting of the plain loss reached the edge quality of our loss.");

// ---------- 10. what did not help ----------
s = light("What we tried that did not help", "Experiments");
const tried = [
  ["✗", "Per-object loss", "Making each object's shape right on its own: no effect on edges. Dropped.", HEX.accent4],
  ["✗", "Masks inside the network", "Feeding outlines into the decoder: no change at all. Dropped.", HEX.accent4],
  ["✓", "YOLO masks vs perfect masks", "Hand-labelled masks give the same result, so the cheap detector is enough.", HEX.accent3],
];
tried.forEach(([icon, h, b, col], i) => {
  const y = 1.25 + i * 1.2;
  card(s, 0.5, y, 9.0, 1.0, "tried" + i);
  circle(s, 0.75, y + 0.22, 0.55, icon, col, "triedIcon" + i);
  text(s, h, { x: 1.55, y: y + 0.12, w: 7.7, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  text(s, b, { x: 1.55, y: y + 0.52, w: 7.7, h: 0.4, fontSize: 14 });
});
s.addNotes("Two other ideas did not work, and we report them. A per-object scale-invariant loss had no effect on edges. Giving the masks to the decoder through a zero-initialised branch changed nothing; the network already sees the RGB image the masks come from. And a useful positive: YOLO masks work as well as NYU's hand-labelled masks, so the method needs no manual labels.");

// ---------- 11. main result ----------
pres.addSection({ title: "Results" });
s = light("Result: same depth accuracy, cleaner edges", "Results");
image(s, "view_ctrl.jpg", 0.5, 1.25, 2.9, 2.18, "resCtrl");
image(s, "view_method.jpg", 3.6, 1.25, 2.9, 2.18, "resMethod");
text(s, "Standard fine-tune", { x: 0.5, y: 3.5, w: 2.9, h: 0.3, fontSize: 14, bold: true, color: C.accent2 });
text(s, "With our edge loss", { x: 3.6, y: 3.5, w: 2.9, h: 0.3, fontSize: 14, bold: true, color: C.accent1 });
text(s, "NYU test, 654 images, 3 seeds each", { x: 0.5, y: 3.95, w: 6.0, h: 0.3, fontSize: 12, color: C.accent5 });
const res = [["Depth error", "0.092 = 0.092", "unchanged", C.text2], ["Edge accuracy (F1)", "0.111 to 0.123", "+11%", C.accent1], ["Flying pixels", "60.3% to 55.4%", "−4.9 points", C.accent1]];
res.forEach(([h, v, d, col], i) => {
  const y = 1.25 + i * 1.12;
  card(s, 6.8, y, 2.7, 0.98, "res" + i);
  text(s, h, { x: 7.0, y: y + 0.08, w: 2.4, h: 0.3, fontSize: 13, color: C.text1 });
  text(s, v, { x: 7.0, y: y + 0.36, w: 2.4, h: 0.4, fontSize: 20, bold: true, color: col });
  text(s, d, { x: 7.0, y: y + 0.7, w: 2.4, h: 0.25, fontSize: 11, color: C.accent5 });
});
text(s, "Every edge gain is 5 to 15 times larger than the seed-to-seed spread.", { x: 0.5, y: 4.4, w: 9.0, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
s.addNotes("The main result on the NYU test set, 3 seeds each. Depth error is identical, 0.092 for both. Boundary F1 improves from 0.111 to 0.123, and flying pixels drop from 60.3 to 55.4 percent. These differences are 5 to 15 times the spread between seeds, and the paired test gives p below 0.001. The images show the bed edge from a rotated camera: the sheet of red points under the bed mostly disappears. This is one of the best examples; the numbers are the averages. One lesson: when we first picked the best validation checkpoint for each seed, the noise hid this gain; comparing last-epoch weights fixed that.");

// ---------- 12. unseen data ----------
s = light("On rooms it has never seen", "Results");
const unseen = [
  ["✓", "Fewer flying pixels on both new datasets", "iBims-1: 56.4% to 53.9%, DIODE: 33.9% to 32.9%", HEX.accent3],
  ["✗", "Edges placed slightly less precisely (iBims-1)", "the jump is sharper, but can land a pixel or two off", HEX.accent4],
  ["✗", "Fine-tuning learns NYU's room size", "DIODE rooms are really 1.26 times bigger than predicted (original), 1.39 times (fine-tuned)", HEX.accent4],
];
unseen.forEach(([icon, h, b, col], i) => {
  const y = 1.25 + i * 1.2;
  card(s, 0.5, y, 9.0, 1.0, "unseen" + i);
  circle(s, 0.75, y + 0.22, 0.55, icon, col, "unseenIcon" + i);
  text(s, h, { x: 1.55, y: y + 0.12, w: 7.7, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  text(s, b, { x: 1.55, y: y + 0.52, w: 7.7, h: 0.4, fontSize: 14 });
});
text(s, "The original (zero-shot) model still has the best edges on new data.", { x: 0.5, y: 4.85, w: 9, h: 0.35, fontSize: 14, italic: true, color: C.accent5 });
s.addNotes("On data never used in training, the flying-pixel reduction holds on both iBims-1 and DIODE. But we are honest about two weaknesses. On iBims-1 the method's edges are placed a little less precisely, measured by the depth-boundary error. And fine-tuning on NYU teaches the model NYU's small rooms: on DIODE every model predicts rooms too small: real rooms are 1.26 times bigger than predicted for the original model and 1.39 times after fine-tuning. The original zero-shot model still keeps the sharpest boundaries on new data.");

// ---------- 13. WiSE-FT ----------
s = light("Bonus: blending old and new weights", "Results");
image(s, "wise.png", 0.5, 1.2, 5.6, 3.39, "wise", false);
card(s, 6.4, 1.2, 3.1, 3.6, "wiseCard");
text(s, [
  { text: "mix = (1 − α) original + α fine-tuned", options: { bold: true, color: C.text2, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Our method is better at every mix", options: { bold: true, breakLine: true } },
  { text: "same accuracy, fewer flying pixels", options: { fontSize: 14, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Halfway mixes generalise best", options: { bold: true, breakLine: true } },
  { text: "iBims-1 error 0.134, better than either model alone", options: { fontSize: 14 } },
], { x: 6.6, y: 1.4, w: 2.75, h: 3.3, fontSize: 15 });
text(s, "Technique: WiSE-FT (Wortsman et al., CVPR 2022). No extra training needed.", { x: 0.5, y: 4.75, w: 5.6, h: 0.35, fontSize: 12, color: C.accent5 });
s.addNotes("A bonus experiment with an existing technique, WiSE-FT. We simply average the original and fine-tuned weights with a mixing factor alpha, which needs no training. Each curve goes from the original model on the right to the fully fine-tuned model on the left. Our method's curve is below the control's at every mix: same accuracy, fewer flying pixels. And on iBims-1 the halfway mixes beat both endpoints, error 0.134 versus 0.148 and 0.162.");

// ---------- 14. 3D scenes ----------
pres.addSection({ title: "3D" });
s = light("3D scenes: every object is its own point cloud", "3D");
image(s, "scene.jpg", 0.5, 1.2, 9.0, 2.25, "scene", false);
text(s, "Each detected object gets its own 3D points, distance and size, saved as files you can open in 3D viewers.",
  { x: 0.5, y: 3.55, w: 5.2, h: 0.9, fontSize: 15 });
image(s, "failure.jpg", 6.0, 3.6, 3.5, 0.66, "failure", false);
text(s, "Failure case: mirrors and doors (YOLO has no class for them)", { x: 6.0, y: 4.32, w: 3.5, h: 0.55, fontSize: 12, color: C.accent5 });
s.addNotes("Application one: a labelled 3D scene from one photo. The depth gives the 3D points and the YOLO masks split them into objects; here a bed at 2.3 metres and a TV at 3.5 metres, each saved as its own point cloud with a size. A failure case: in a bathroom, every model smears the door edge, and the fine-tuned ones put the mirror reflection behind the wall. YOLO has no door or mirror class, so our loss can't act there.");

// ---------- 15. people in 3D ----------
s = light("People in 3D from a normal video", "3D");
s.addMedia({ type: "video", path: path.join(ROOT, "results", "tracking", "walking_xyz_method.mp4"), cover: "data:image/jpeg;base64," + require("fs").readFileSync(A("tracking.jpg")).toString("base64"),
  x: 0.5, y: 1.2, w: 9.0, h: 2.45, objectName: "trackingVideo" });
stat(s, 0.5, 3.8, 4.35, "0.64 m to under 0.3 m", "error in each person's distance (TUM RGB-D)", C.accent1, "p1");
stat(s, 5.15, 3.8, 4.35, "0.58 to 0.81", "identity score with OSNet person ReID", C.accent1, "p2");
s.addNotes("Application two: people in 3D from video. YOLO finds people, a tracker keeps an ID per person, and our depth gives each person's distance and position on a top-down map; the rings are the Kinect ground truth. Fine-tuning cuts the per-person distance error from about 0.64 metres to 0.13 to 0.27 metres, depending on the sequence. For tracking we hand-labelled who is who in six sequences: the default tracker swapped the two men, so we added OSNet, a person re-identification network, which raised identity F1 from 0.58 to 0.81 on sequences we didn't tune on.");

// ---------- 16. takeaways ----------
pres.addSection({ title: "End" });
s = dark("Takeaways", null, "End");
const take = [
  "Object outlines + real sensor depth make a simple loss that cleans up 3D edges",
  "Same depth accuracy, ~5 points fewer flying pixels, also on unseen rooms",
  "Limits: edges less precise on new data, NYU room-size bias, small model only",
];
take.forEach((t, i) => {
  const y = 2.95 + i * 0.68;
  circle(s, 0.6, y, 0.45, String(i + 1), i === 2 ? HEX.accent2 : HEX.accent1, "takeNum" + i);
  text(s, t, { x: 1.25, y: y + 0.02, w: 8.2, h: 0.45, fontSize: 17, color: C.background1, valign: "middle" });
});
s.addNotes("To wrap up: object outlines and real sensor depth give a simple loss that cleans up object edges in 3D. It keeps depth accuracy, removes about 5 points of flying pixels, and the reduction carries over to unseen rooms. Limits: edges are placed less precisely on new data, fine-tuning learns NYU's room sizes, and we only tested the Small model.");

// ---------- 17. questions ----------
s = dark("Thank you! Questions?", null, "End");
text(s, REPO, { x: 0.6, y: 2.95, w: 8.8, h: 0.45, fontSize: 20, bold: true, color: HEX.accent6, hyperlink: { url: "https://" + REPO } });
text(s, "Code, all results, 3D scenes and demo videos", { x: 0.6, y: 3.45, w: 8.8, h: 0.4, fontSize: 16, color: "CADCFC" });
s.addNotes("Thank you. Everything is in the repository. Happy to take questions.");

// ---------- write ----------
(async () => {
  const out = path.join(__dirname, "RGB-D_Scene_talk.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(out, THEME);
  console.log("->", out);
})();
