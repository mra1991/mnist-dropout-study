/* Compare the released offline JavaScript engine with the frozen PyTorch reference. */
"use strict";

const fs = require("node:fs");
const inference = require("./inference.js");

/** Check fixed-sample predictions and numeric tolerances for the actual embedded payload. */
function compare(path) {
  const bundle = JSON.parse(fs.readFileSync(path, "utf8"));
  const predict = inference.create(bundle);
  let maxLogitDifference = 0;
  let maxProbabilityDifference = 0;
  const digits = [];
  bundle.samples.forEach((sample, index) => {
    const got = predict(inference.bytes(sample));
    const expected = bundle.reference[index];
    const digit = got.probabilities.indexOf(Math.max(...got.probabilities));
    if (digit !== expected.digit) throw new Error("Predicted digit mismatch for sample " + index);
    digits.push(digit);
    got.logits.forEach((value, i) => {
      maxLogitDifference = Math.max(maxLogitDifference, Math.abs(value - expected.logits[i]));
      maxProbabilityDifference = Math.max(maxProbabilityDifference,
        Math.abs(got.probabilities[i] - expected.probabilities[i]));
    });
  });
  if (!(maxLogitDifference < 0.00015 && maxProbabilityDifference < 0.00002)) {
    throw new Error("Browser numerical parity exceeded tolerance");
  }
  return { samples: digits.length, predicted_digits: digits, max_logit_difference: maxLogitDifference,
    max_probability_difference: maxProbabilityDifference };
}

process.stdout.write(JSON.stringify(compare(process.argv[2])) + "\n");
