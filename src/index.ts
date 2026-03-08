import { DynamicNetwork } from './dynamic-network.js';
import { trainingFeatures, trainingTargets, testingFeatures, testingTargets } from './dataset.js';

const INPUTS = 36;
const OUTPUTS = 2;


console.log("Експеримент 1: Мережа без прихованого шару");
const netNoHidden = new DynamicNetwork([INPUTS, OUTPUTS], { lr: 0.1 });
netNoHidden.fit(trainingFeatures, trainingTargets);
netNoHidden.evaluate(testingFeatures, testingTargets);


console.log("Експеримент 2: Мережа з одним прихованим шаром");
const netOneHidden = new DynamicNetwork([INPUTS, 16, OUTPUTS], { lr: 0.2 });
netOneHidden.fit(trainingFeatures, trainingTargets);
netOneHidden.evaluate(testingFeatures, testingTargets);


console.log("Експеримент 3: Мережа з двома прихованими шарами");
const netTwoHidden = new DynamicNetwork([INPUTS, 12, 12, OUTPUTS], { lr: 0.2 });
netTwoHidden.fit(trainingFeatures, trainingTargets);
netTwoHidden.evaluate(testingFeatures, testingTargets);


console.log("Експеримент 4: Функція Tanh");
const netTanh = new DynamicNetwork([INPUTS, 12, OUTPUTS], { 
    lr: 0.1,           
    activation: 'tanh'   
});
netTanh.fit(trainingFeatures, trainingTargets);
netTanh.evaluate(testingFeatures, testingTargets);

console.log("Експеримент 4: Функція Tanh з 2 прихованими шарами");
const netTanh2 = new DynamicNetwork([INPUTS, 12, 12, OUTPUTS], { 
    lr: 0.1,           
    activation: 'tanh'   
});
netTanh2.fit(trainingFeatures, trainingTargets);
netTanh2.evaluate(testingFeatures, testingTargets);


console.log("Експеримент 5: Алгоритм навчання з Momentum");
const netMomentum = new DynamicNetwork([INPUTS, 12, OUTPUTS], { 
    lr: 0.2, 
    momentum: 0.8 
});
netMomentum.fit(trainingFeatures, trainingTargets);
netMomentum.evaluate(testingFeatures, testingTargets);


console.log("Експеримент 6: Функція похибки Cross-Entropy");
const netCrossEntropy = new DynamicNetwork([INPUTS, 12, OUTPUTS], { 
    lr: 0.2, 
    loss: 'cross-entropy' 
});
netCrossEntropy.fit(trainingFeatures, trainingTargets);
netCrossEntropy.evaluate(testingFeatures, testingTargets);

console.log("Експеримент 7: Комбінована мережа");
const netCombient = new DynamicNetwork([INPUTS, 12, 12, OUTPUTS], { 
    lr: 0.1, 
    activation: 'tanh',
    loss: 'cross-entropy',
    momentum: 0.8,
});
netCombient.fit(trainingFeatures, trainingTargets);
netCombient.evaluate(testingFeatures, testingTargets);
