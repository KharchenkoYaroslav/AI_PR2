export class DynamicNetwork {
  layerSizes: number[];
  learningRate: number;
  momentum: number;
  activationType: "sigmoid" | "tanh";
  lossFunction: "mse" | "cross-entropy";
  epochLimit: number;
  minError: number;

  weights: number[][][];
  biases: number[][];
  wVelocities: number[][][];
  bVelocities: number[][];

  constructor(
    layerSizes: number[],
    options: {
      lr?: number;
      momentum?: number;
      activation?: "sigmoid" | "tanh";
      loss?: "mse" | "cross-entropy";
      epochLimit?: number;
      minError?: number;
    } = {},
  ) {
    this.layerSizes = layerSizes;
    this.learningRate = options.lr || 0.1;
    this.momentum = options.momentum || 0; 
    this.activationType = options.activation || "sigmoid";
    this.lossFunction = options.loss || "mse"; 
    this.epochLimit = options.epochLimit || 20000;
    this.minError = options.minError || 0.005;

    this.weights = [];
    this.biases = [];
    this.wVelocities = [];
    this.bVelocities = [];

    for (let l = 1; l < layerSizes.length; l++) {
      const currentSize = layerSizes[l]!;
      const prevSize = layerSizes[l - 1]!;

      this.weights.push(
        Array.from({ length: currentSize }, () =>
          Array.from({ length: prevSize }, () => Math.random() - 0.5),
        ),
      );
      this.biases.push(
        Array.from({ length: currentSize }, () => Math.random() - 0.5),
      );
      this.wVelocities.push(
        Array.from({ length: currentSize }, () =>
          Array.from({ length: prevSize }, () => 0),
        ),
      );
      this.bVelocities.push(Array.from({ length: currentSize }, () => 0));
    }
  }

  activate(val: number): number {
    if (this.activationType === "tanh") return Math.tanh(val);
    return 1 / (1 + Math.exp(-val)); // Сігмоїда
  }

  derivative(val: number): number {
    if (this.activationType === "tanh") return 1 - val * val;
    return val * (1 - val); // Сігмоїда
  }

  forward(input: number[]): number[][] {
    const activations: number[][] = [input];
    let currentActivation = input;

    for (let l = 0; l < this.weights.length; l++) { // Проходимо по кожному шару
      const wLayer = this.weights[l]!;
      const bLayer = this.biases[l]!;
      const nextActivation: number[] = [];

      const isOutputLayer = l === this.weights.length - 1;

      for (let j = 0; j < wLayer.length; j++) { // Проходимо по кожному нейрону в поточному шарі
        let sum = bLayer[j]!;
        for (let i = 0; i < currentActivation.length; i++) { // Проходимо по кожному входу нейрона
          sum += currentActivation[i]! * wLayer[j]![i]!;
        }

        if (isOutputLayer) {
          nextActivation.push(1 / (1 + Math.exp(-sum))); // Для вихідного шару завжди використовуємо сигмоїду
        } else {
          nextActivation.push(this.activate(sum));
        }
      }
      activations.push(nextActivation);
      currentActivation = nextActivation;
    }
    return activations;
  }

  fit(features: number[][], targets: number[][]) {
    for (let epoch = 0; epoch < this.epochLimit; epoch++) { // Проходимо по кожній епосі
      let totalError = 0;

      for (let s = 0; s < features.length; s++) { // Проходимо по кожному зразку в навчальній вибірці
        const x = features[s]!;
        const y = targets[s]!;

        const activations = this.forward(x);
        const output = activations[activations.length - 1]!;

        const deltas: number[][] = Array.from(
          { length: this.weights.length },
          () => [],
        );
        const outLayerIdx = this.weights.length - 1;

        for (let j = 0; j < output.length; j++) { // Обчислюємо помилку вихідного шару та градієнти для наступного шару
          const yVal = y[j]!;
          const outVal = output[j]!;
          const loss = yVal - outVal;
          
          if (this.lossFunction === 'mse') {
            totalError += Math.pow(loss, 2);
            const sigmoidDerivative = outVal * (1 - outVal);
            deltas[outLayerIdx]!.push(loss * sigmoidDerivative);
          } else if (this.lossFunction === 'cross-entropy') {
            const epsilon = 1e-15; 
            const safeOut = Math.max(epsilon, Math.min(1 - epsilon, outVal));
            totalError += -(yVal * Math.log(safeOut) + (1 - yVal) * Math.log(1 - safeOut));
            
            deltas[outLayerIdx]!.push(loss);
          }
        }

        for (let l = outLayerIdx - 1; l >= 0; l--) {  // Проходимо по шарам  зворотнім поширенням
          const currentDeltas = deltas[l]!;
          const nextDeltas = deltas[l + 1]!;
          const nextWeights = this.weights[l + 1]!;
          const currentLayerActivations = activations[l + 1]!;

          for (let j = 0; j < this.weights[l]!.length; j++) {
            let sum = 0;
            for (let k = 0; k < nextDeltas.length; k++) {
              sum += nextDeltas[k]! * nextWeights[k]![j]!;
            }
            currentDeltas.push(
              sum * this.derivative(currentLayerActivations[j]!),
            );
          }
        }

        for (let l = 0; l < this.weights.length; l++) { // Оновлення ваг та зсувів для кожного шару
          const prevAct = activations[l]!;
          const wLayer = this.weights[l]!;
          const wVelLayer = this.wVelocities[l]!;
          const bLayer = this.biases[l]!;
          const bVelLayer = this.bVelocities[l]!;
          const deltaLayer = deltas[l]!;

          for (let j = 0; j < wLayer.length; j++) { // Проходимо по кожному нейрону
            const wRow = wLayer[j]!;
            const wVelRow = wVelLayer[j]!;
            const bVel = bVelLayer[j]!;
            const delta = deltaLayer[j]!;

            for (let i = 0; i < prevAct.length; i++) { // Проходимо по кожному входу 
              const gradient = delta * prevAct[i]!;
              const velocity =
                this.learningRate * gradient + this.momentum * wVelRow[i]!;
              wRow[i]! += velocity;
              wVelRow[i]! = velocity;
            }
            const bVelocity = this.learningRate * delta + this.momentum * bVel;
            bLayer[j]! += bVelocity;
            bVelLayer[j]! = bVelocity;
          }
        }
      }
      
      if (totalError < this.minError) {
        console.log(
          `Навчання успішно завершено на епосі: ${epoch} (Похибка: ${totalError.toFixed(5)})`,
        );
        break;
      }
    }
  }

  evaluate(testFeatures: number[][], expectedTargets: number[][]): void {
    let correct = 0;
    for (let s = 0; s < testFeatures.length; s++) {
      const activations = this.forward(testFeatures[s]!);
      const rawPredictions = activations[activations.length - 1]!;

      const predictedVal = rawPredictions.map((v) => (v >= 0.5 ? 1 : 0));
      const target = expectedTargets[s]!;

      if (predictedVal[0] === target[0] && predictedVal[1] === target[1])
        correct++;

      console.log(
        `Очікувано: [${target.join(", ")}] | Отримано: [${predictedVal.join(", ")}] (Сирі: ${rawPredictions.map((v) => v.toFixed(3)).join(", ")})`,
      );
    }
    console.log(
      `Точність: ${((correct / testFeatures.length) * 100).toFixed(1)}%\n`,
    );
  }
}