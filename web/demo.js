/* Connect drawing, upload, samples and experiment inspection to the offline exports. */
"use strict";

const get = id => document.getElementById(id);
const bundle = JSON.parse(get("model-data").textContent);
const study = JSON.parse(get("study-data").textContent);
const predict = MnistInference.create(bundle);
const presets = bundle.samples.map(MnistInference.bytes);
const drawing = get("drawing");
const inkContext = drawing.getContext("2d", { willReadFrequently: true });
const preview = get("preview");
const architectureLabel = { original: "Original MLP", wide: "Wider MLP", cnn: "Small CNN" };
const curveColors = ["#00766a", "#315ba6", "#b45309"];
let drawingPointer = null;
let previousPoint = null;
let newDrawing = true;

/** Create a scratch bitmap used to resize or display an image. */
function makeCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/** Paint network pixels with no resampling so the preview reflects the real input. */
function paintPixels(canvas, pixels) {
  const context = canvas.getContext("2d");
  const image = context.createImageData(28, 28);
  pixels.forEach((value, index) => {
    const offset = index * 4;
    image.data[offset] = image.data[offset + 1] = image.data[offset + 2] = value;
    image.data[offset + 3] = 255;
  });
  context.putImageData(image, 0, 0);
}

/** Show the upscaled input in the drawing pad without smoothing its pixels. */
function paintPad(pixels) {
  const bitmap = makeCanvas(28, 28);
  paintPixels(bitmap, pixels);
  inkContext.imageSmoothingEnabled = false;
  inkContext.drawImage(bitmap, 0, 0, drawing.width, drawing.height);
}

/** Reset the pad, preview and output before preparing a different digit. */
function blank() {
  inkContext.fillStyle = "#101920";
  inkContext.fillRect(0, 0, drawing.width, drawing.height);
  preview.getContext("2d").clearRect(0, 0, 28, 28);
  get("digit").textContent = "–";
  get("bars").replaceChildren();
}

/** Show the top softmax class and all ten probabilities in digit order. */
function showPrediction(pixels) {
  paintPixels(preview, pixels);
  const { probabilities } = predict(pixels);
  const best = probabilities.indexOf(Math.max(...probabilities));
  get("digit").textContent = best;
  const bars = get("bars");
  bars.replaceChildren();
  probabilities.forEach((value, digit) => {
    const row = document.createElement("div");
    const track = document.createElement("span");
    const fill = document.createElement("span");
    const label = document.createElement("span");
    const number = document.createElement("span");
    row.className = "probability";
    track.className = "track";
    fill.className = digit === best ? "fill winner" : "fill";
    fill.style.width = (value * 100) + "%";
    label.textContent = digit;
    number.className = "value";
    number.textContent = (value * 100).toFixed(1) + "%";
    track.append(fill);
    row.append(label, track, number);
    bars.append(row);
  });
}

/** Use the original official sample pixels directly, bypassing upload preprocessing. */
function chooseSample(digit) {
  paintPad(presets[digit]);
  showPrediction(presets[digit]);
  get("status").textContent = "Official MNIST sample labeled " + digit + ".";
  get("samples").value = String(digit);
  newDrawing = true;
}

/** Estimate the background and cut out the visible part of a dark or light digit. */
function cropInk(canvas) {
  const { width, height } = canvas;
  const source = canvas.getContext("2d").getImageData(0, 0, width, height).data;
  const luminance = new Float32Array(width * height);
  const visible = [];
  for (let i = 0; i < luminance.length; i += 1) {
    const offset = i * 4;
    luminance[i] = 0.299 * source[offset] + 0.587 * source[offset + 1] + 0.114 * source[offset + 2];
    if (source[offset + 3] > 127) visible.push(luminance[i]);
  }
  if (!visible.length) return null;
  visible.sort((a, b) => a - b);
  const backing = visible[Math.floor(visible.length / 2)] > 127 ? 0 : 255;

  // Resolve transparency, then infer background from the outermost pixels.
  const border = [];
  for (let i = 0; i < luminance.length; i += 1) {
    const alpha = source[4 * i + 3] / 255;
    luminance[i] = alpha * luminance[i] + (1 - alpha) * backing;
    const x = i % width;
    const y = Math.floor(i / width);
    if (x === 0 || y === 0 || x === width - 1 || y === height - 1) border.push(luminance[i]);
  }
  border.sort((a, b) => a - b);
  const background = border[Math.floor(border.length / 2)];
  let peak = 0;
  for (let i = 0; i < luminance.length; i += 1) {
    luminance[i] = Math.max(0, background >= 128 ? background - luminance[i] : luminance[i] - background);
    peak = Math.max(peak, luminance[i]);
  }
  if (peak < 12) return null;

  // Keep grayscale edge detail while using a stronger threshold for the crop bounds.
  const ink = makeCanvas(width, height);
  const context = ink.getContext("2d");
  const image = context.createImageData(width, height);
  let left = width;
  let right = -1;
  let top = height;
  let bottom = -1;
  for (let i = 0; i < luminance.length; i += 1) {
    const value = Math.round(255 * luminance[i] / peak);
    const offset = 4 * i;
    image.data[offset] = image.data[offset + 1] = image.data[offset + 2] = value;
    image.data[offset + 3] = 255;
    if (value > 35) {
      const x = i % width;
      const y = Math.floor(i / width);
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x);
      bottom = Math.max(bottom, y);
    }
  }
  context.putImageData(image, 0, 0);
  return { ink, left, top, width: right - left + 1, height: bottom - top + 1 };
}

/** Resize to a 20-pixel box and center the digit's intensity on a 28 by 28 image. */
function prepare(canvas) {
  const crop = cropInk(canvas);
  if (!crop) return null;
  const scale = 20 / Math.max(crop.width, crop.height);
  const width = Math.max(1, Math.round(crop.width * scale));
  const height = Math.max(1, Math.round(crop.height * scale));
  const patch = makeCanvas(width, height);
  const context = patch.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(crop.ink, crop.left, crop.top, crop.width, crop.height, 0, 0, width, height);
  const data = context.getImageData(0, 0, width, height).data;
  let sum = 0;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < width * height; i += 1) {
    const value = data[4 * i];
    sum += value;
    sumX += (i % width) * value;
    sumY += Math.floor(i / width) * value;
  }
  if (!sum) return null;
  const left = Math.max(0, Math.min(28 - width, Math.round(13.5 - sumX / sum)));
  const top = Math.max(0, Math.min(28 - height, Math.round(13.5 - sumY / sum)));
  const pixels = new Uint8Array(784);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) pixels[(top + y) * 28 + left + x] = data[4 * (y * width + x)];
  }
  return pixels;
}

/** Translate pointer coordinates from CSS size into bitmap size. */
function point(event) {
  const bounds = drawing.getBoundingClientRect();
  return [(event.clientX - bounds.left) * drawing.width / bounds.width,
          (event.clientY - bounds.top) * drawing.height / bounds.height];
}

/** Draw a round stroke and its end cap, including a single stationary tap. */
function stroke(start, end) {
  inkContext.strokeStyle = inkContext.fillStyle = "#fff";
  inkContext.lineWidth = 15;
  inkContext.lineCap = "round";
  inkContext.beginPath();
  inkContext.moveTo(...start);
  inkContext.lineTo(...end);
  inkContext.stroke();
  inkContext.beginPath();
  inkContext.arc(end[0], end[1], 7.5, 0, 2 * Math.PI);
  inkContext.fill();
}

/** Capture a single pointer so touch, pen, and mouse strokes share the same path. */
function startStroke(event) {
  if (drawingPointer !== null || event.button !== 0) return;
  if (newDrawing) blank();
  newDrawing = false;
  drawingPointer = event.pointerId;
  drawing.setPointerCapture(drawingPointer);
  previousPoint = point(event);
  stroke(previousPoint, previousPoint);
  get("samples").value = "";
}

/** Add a line segment while the captured pointer is moving. */
function continueStroke(event) {
  if (drawingPointer !== event.pointerId) return;
  const next = point(event);
  stroke(previousPoint, next);
  previousPoint = next;
}

/** Center and classify the pad when a stroke finishes. */
function finishStroke(event) {
  if (drawingPointer !== event.pointerId) return;
  drawingPointer = null;
  const pixels = prepare(drawing);
  if (pixels) showPrediction(pixels);
  get("status").textContent = pixels ? "Drawing centered and scaled." : "Draw one digit in the square.";
}

/** Decode an image locally and classify its centered foreground. */
async function uploadImage(event) {
  const file = event.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    // Keep processing responsive even with a high-resolution photograph.
    const scale = Math.min(1, 512 / Math.max(image.width, image.height));
    const canvas = makeCanvas(Math.max(1, Math.round(image.width * scale)),
                              Math.max(1, Math.round(image.height * scale)));
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const pixels = prepare(canvas);
    blank();
    get("samples").value = "";
    newDrawing = true;
    if (pixels) {
      paintPad(pixels);
      showPrediction(pixels);
    }
    get("status").textContent = pixels ? "Uploaded digit centered and scaled." : "Choose a contrasting digit with a clear margin.";
  } catch {
    get("status").textContent = "Could not read the image. Choose a PNG or JPEG.";
  } finally {
    URL.revokeObjectURL(url);
    event.target.value = "";
  }
}

/** Format one accuracy in percent or one signed difference in percentage points. */
function percent(value) { return (value * 100).toFixed(2) + "%"; }
function points(value) {
  const rounded = (value * 100).toFixed(2);
  if (Number(rounded) === 0) return "0.00 pp";
  return (value > 0 ? "+" : "") + rounded + " pp";
}

/** Format measured inclusive runtime without converting it to a benchmark estimate. */
function duration(seconds) { return seconds < 60 ? seconds.toFixed(1) + " s" : (seconds / 60).toFixed(1) + " min"; }

/** Fill table cells as text so exported records cannot become markup. */
function appendRow(body, values) {
  const row = body.insertRow();
  for (const value of values) row.insertCell().textContent = value;
}

/** Render every completed configuration with matched 12- and 40-epoch columns. */
function renderComparison() {
  const body = get("comparison").tBodies[0];
  const format = row => {
    const deviation = row.test_accuracy_sd;
    return percent(row.test_accuracy_mean) + (deviation === null ? "" : " ± " + (deviation * 100).toFixed(2) + " pp");
  };
  for (const arch of Object.keys(architectureLabel)) {
    const lateRows = study.summary.filter(row => row.architecture === arch && row.horizon === 40)
      .sort((a, b) => a.drop_percent - b.drop_percent);
    for (const late of lateRows) {
      const early = study.summary.find(row => row.architecture === arch && row.horizon === 12 &&
                                              row.drop_percent === late.drop_percent);
      appendRow(body, [architectureLabel[arch], late.drop_percent + "%", late.n_seeds, format(early),
                       format(late), points(late.test_accuracy_mean - early.test_accuracy_mean),
                       duration(late.seconds_to_horizon_mean)]);
    }
  }
}

/** Draw one metric over all epochs with a line per seed and markers at selected checkpoints. */
function plotCurves(histories, metric) {
  const chart = get("curves");
  const width = Math.max(270, Math.round(chart.getBoundingClientRect().width));
  const height = 292;
  const ratio = window.devicePixelRatio || 1;
  chart.width = width * ratio;
  chart.height = height * ratio;
  const context = chart.getContext("2d");
  context.scale(ratio, ratio);
  const margin = { left: 59, right: 18, top: 20, bottom: 55 };
  const values = histories.flatMap(run => run.epochs.map(row => row[metric]));
  const accuracy = metric.endsWith("accuracy");
  const lower = Math.max(0, Math.min(...values) - (accuracy ? 0.004 : 0.01));
  const upper = Math.max(...values) + (accuracy ? 0.004 : 0.01);
  const x = epoch => margin.left + (epoch - 1) / 39 * (width - margin.left - margin.right);
  const y = value => margin.top + (upper - value) / (upper - lower) * (height - margin.top - margin.bottom);
  context.font = "12px system-ui";
  context.fillStyle = "#496071";
  context.textAlign = "right";
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = lower + (upper - lower) * tick / 4;
    context.fillText(accuracy ? (value * 100).toFixed(1) + "%" : value.toFixed(3), margin.left - 7, y(value) + 4);
    context.strokeStyle = "#dce6e4";
    context.beginPath();
    context.moveTo(margin.left, y(value));
    context.lineTo(width - margin.right, y(value));
    context.stroke();
  }
  context.textAlign = "center";
  const baseline = height - margin.bottom;
  for (const tick of [1, 12, 20, 30, 40]) context.fillText(String(tick), x(tick), baseline + 16);
  context.fillText("Epoch", (width + margin.left - margin.right) / 2, baseline + 35);
  context.setLineDash([5, 4]);
  context.strokeStyle = "#546878";
  context.beginPath();
  context.moveTo(x(12), margin.top);
  context.lineTo(x(12), baseline);
  context.stroke();
  context.setLineDash([]);

  histories.forEach((run, index) => {
    const color = curveColors[index];
    context.strokeStyle = context.fillStyle = color;
    context.lineWidth = 2;
    context.beginPath();
    run.epochs.forEach((row, i) => {
      if (i === 0) context.moveTo(x(row.epoch), y(row[metric]));
      else context.lineTo(x(row.epoch), y(row[metric]));
    });
    context.stroke();
    for (const horizon of ["12", "40"]) {
      const row = run.epochs[run.best[horizon].epoch - 1];
      context.beginPath();
      context.arc(x(row.epoch), y(row[metric]), 3.5, 0, 2 * Math.PI);
      context.fill();
    }
    context.fillText("Seed " + run.seed, margin.left + index * 80 + 26, 13);
  });
  chart.setAttribute("aria-label", get("metric").selectedOptions[0].text + " across 40 epochs for seeds " +
                     histories.map(run => run.seed).join(", ") + ".");
}

/** Update the chart and selected checkpoint table for the current pair of filters. */
function renderExplorer() {
  const arch = get("architecture").value;
  const rate = Number(get("dropout").value);
  // Show the trained layer sizes and parameter count alongside the selected curves.
  const widths = study.config.mlp_widths?.[arch];
  const layers = widths ? widths.map(size => size.toLocaleString("en-US")).join(" → ")
    : (arch === "cnn" ? "16 → 32 convolution channels, 128-unit head" : "");
  const parameters = study.config.parameters[arch].toLocaleString("en-US") + " trainable parameters";
  get("architecture-shape").textContent = layers ? layers + " · " + parameters : parameters;
  const histories = study.histories.filter(run => run.architecture === arch && run.drop_percent === rate);
  const body = get("individual").tBodies[0];
  body.replaceChildren();
  for (const history of histories) {
    const scores = study.runs.filter(run => run.architecture === arch && run.drop_percent === rate &&
                                            run.seed === history.seed);
    const early = scores.find(run => run.horizon === 12);
    const late = scores.find(run => run.horizon === 40);
    appendRow(body, [history.seed, early.selected_epoch, percent(early.test_accuracy),
                     late.selected_epoch, percent(late.test_accuracy), duration(history.seconds)]);
  }
  plotCurves(histories, get("metric").value);
}

/** Offer only rates with completed runs under the selected architecture. */
function updateRates(preferred) {
  const rates = [...new Set(study.histories.filter(run => run.architecture === get("architecture").value)
    .map(run => run.drop_percent))].sort((a, b) => a - b);
  const control = get("dropout");
  control.replaceChildren(...rates.map(rate => new Option(rate + "%", rate)));
  if (rates.includes(preferred)) control.value = preferred;
  renderExplorer();
}

/** Wire controls after parsing the offline model and metrics. */
function initialize() {
  const selected = bundle.selected;
  get("model-label").textContent = architectureLabel[selected.architecture] + " · " + selected.drop_percent +
    "% training dropout · seed " + selected.seed + " · epoch " + selected.selected_epoch +
    " checkpoint selected through " + selected.horizon + " epochs";
  drawing.addEventListener("pointerdown", startStroke);
  drawing.addEventListener("pointermove", continueStroke);
  drawing.addEventListener("pointerup", finishStroke);
  drawing.addEventListener("pointercancel", finishStroke);
  get("clear").addEventListener("click", () => {
    blank();
    newDrawing = false;
    get("samples").value = "";
    get("status").textContent = "Draw one digit.";
  });
  get("file").addEventListener("change", uploadImage);
  get("samples").replaceChildren(new Option("Choose", ""), ...presets.map((_, digit) => new Option(digit, digit)));
  get("samples").addEventListener("change", event => {
    if (event.target.value !== "") chooseSample(Number(event.target.value));
  });
  chooseSample(7);

  get("coverage").textContent = study.progress.completed_runs + " of " + study.progress.planned_runs +
    " runs completed · " + (study.progress.training_seconds / 60).toFixed(2) +
    " min on " + (study.environment.gpu || "CPU");
  const arch = get("architecture");
  Object.entries(architectureLabel).forEach(([key, label]) => {
    if (study.histories.some(run => run.architecture === key)) arch.add(new Option(label, key));
  });
  arch.value = selected.architecture;
  arch.addEventListener("change", () => updateRates(Number(get("dropout").value)));
  get("dropout").addEventListener("change", renderExplorer);
  get("metric").addEventListener("change", renderExplorer);
  renderComparison();
  updateRates(selected.drop_percent);
  window.addEventListener("resize", renderExplorer);
}

initialize();
