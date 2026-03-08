const verticalLine = [
    0, 0, 1, 1, 0, 0,
    0, 0, 1, 1, 0, 0,
    0, 0, 1, 1, 0, 0,
    0, 0, 1, 1, 0, 0,
    0, 0, 1, 1, 0, 0,
    0, 0, 1, 1, 0, 0
];

const horizontalLine = [
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0
];

const twoVerticalLines = [
    1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1
];

const twoHorizontalLines = [
    1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1
];

export const trainingFeatures = [verticalLine, horizontalLine, twoVerticalLines, twoHorizontalLines];
export const trainingTargets = [
    [0, 0], // Вертикальна
    [0, 1], // Горизонтальна
    [1, 0], // Дві вертикальні
    [1, 1]  // Дві горизонтальні
];

function addNoise(pattern: number[], noiseLevel: number = 0.1): number[] {
    return pattern.map(pixel => Math.random() < noiseLevel ? (pixel === 1 ? 0 : 1) : pixel);
}

export const testingFeatures = [
    addNoise(verticalLine, 0.1),
    addNoise(horizontalLine, 0.1),
    addNoise(twoVerticalLines, 0.1),
    addNoise(twoHorizontalLines, 0.1),
    addNoise(verticalLine, 0.15),
    addNoise(horizontalLine, 0.15)
];

export const testingTargets = [
    [0, 0], [0, 1], [1, 0], [1, 1], [0, 0], [0, 1]
];