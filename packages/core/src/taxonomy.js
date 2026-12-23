export const SIGNAL_IDS = [
  "catastrophizing",
  "fatalism",
  "fearmongering",
  "cynical_rage",
  "yes_sayer",
];

export const SIGNAL_META = {
  catastrophizing: {
    id: "catastrophizing",
    label: "Catastrophizing",
    shortLabel: "Collapse",
    tone: "doom",
    description: "Apocalyptic framing, 'it's over', irreversible collapse rhetoric",
  },
  fatalism: {
    id: "fatalism",
    label: "Fatalism & Nihilism",
    shortLabel: "Fatalism",
    tone: "doom",
    description: "Learned helplessness, blackpilling, 'nothing matters / why try'",
  },
  fearmongering: {
    id: "fearmongering",
    label: "Fearmongering",
    shortLabel: "Panic",
    tone: "doom",
    description: "Urgent existential dread, crash panic, fear-amplifying claims",
  },
  cynical_rage: {
    id: "cynical_rage",
    label: "Cynical Anti-Hope",
    shortLabel: "Cynicism",
    tone: "doom",
    description: "Bitter mockery of optimism, zero-sum despair about humanity",
  },
  yes_sayer: {
    id: "yes_sayer",
    label: "Yes-Sayer Energy",
    shortLabel: "Yes-Sayer",
    tone: "affirm",
    description: "High agency, building, gratitude, resilience, Amor Fati spirit",
  },
};

export const DEFAULT_CALIBRATION = {
  temperature: 1.0,
  yellowThreshold: 0.35,
  redThreshold: 0.65,
  yesSayerThreshold: 0.42,
};

export const BANDS = {
  GREEN: "green",
  YELLOW: "yellow",
  RED: "red",
};

export function sigmoid(x) {
  const clamped = Math.max(-30, Math.min(30, Number(x) || 0));
  return 1 / (1 + Math.exp(-clamped));
}

export function calibrateLogit(logit, temperature = 1.0) {
  const t = Number(temperature) > 0 ? Number(temperature) : 1.0;
  return sigmoid(Number(logit) / t);
}

export function resolveBand(doomProb, thresholds = DEFAULT_CALIBRATION) {
  const red = thresholds.redThreshold ?? 0.65;
  const yellow = thresholds.yellowThreshold ?? 0.35;
  if (doomProb >= red) return BANDS.RED;
  if (doomProb >= yellow) return BANDS.YELLOW;
  return BANDS.GREEN;
}

export function interpretPrediction(doomLogit, signalLogits, calibration = DEFAULT_CALIBRATION) {
  const doomProb = calibrateLogit(doomLogit, calibration.temperature ?? 1.0);
  const doomPct = Math.round(doomProb * 100);
  const band = resolveBand(doomProb, calibration);

  const signals = {};
  for (let i = 0; i < SIGNAL_IDS.length; i++) {
    signals[SIGNAL_IDS[i]] = sigmoid(signalLogits[i] ?? 0);
  }

  const isYesSayer =
    band === BANDS.GREEN &&
    doomProb < 0.30 &&
    signals.yes_sayer >= (calibration.yesSayerThreshold ?? 0.50);

  let verdictLabel = "Clear";
  if (band === BANDS.RED) {
    verdictLabel = doomPct >= 82 ? "Heavy Doom" : "Doompost";
  } else if (band === BANDS.YELLOW) {
    verdictLabel = "Mild Doom";
  } else if (isYesSayer) {
    verdictLabel = "Yes-Sayer";
  }

  // Pick top active doom driver for concise tooltip summary
  const doomDrivers = SIGNAL_IDS.slice(0, 4)
    .map((id) => ({ id, score: signals[id], ...SIGNAL_META[id] }))
    .sort((a, b) => b.score - a.score);

  return {
    doomProb,
    doomPct,
    band,
    isYesSayer,
    verdictLabel,
    signals,
    topDriver: doomDrivers[0],
  };
}
