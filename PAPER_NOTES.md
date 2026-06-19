## 1. Central Claim

This paper proposes the backpropagation algorithm as an efficient method for training multilayer neural networks.
The authors argue that while single-layer perceptrons are unable to solve many complex non-linearly separable problems, multilayer feedforward networks can learn such tasks if the error at the output layer is propagated backward through the network and used to update connection weights.
The claim of the paper is that gradient descent combined with backward error propagation enables neural networks to learn meaningful patterns and solve more complex pattern recognition tasks.

## 2. Core Architecture
The paper uses a multilayer feedforward neural network consisting of:
Input Layer , Hidden Layer , Output Layer

The learning process consists of four main steps:
1. **Forward Pass**  
   Input is passed through the network, where each neuron computes a weighted sum of inputs followed by an activation function.
2. **Error Calculation**  
   The output is compared with the target using the squared error function:  
   Squared Error Function:
E = (1/2) × sum of squared differences between predicted and target output
3. **Backpropagation**  
   Using the chain rule, error gradients are propagated backward from output layer to hidden layers to determine contribution of each weight to the final error.
4. **Weight Update**  
   Weights are updated using gradient descent:
   change in weight = - learning rate × gradient of error with respect to weight
This process is repeated iteratively until the network minimizes prediction error.

## 3. Evaluation
The paper demonstrates the effectiveness of backpropagation using tasks such as symmetry detection.
The main observation is that hidden layers allow the network to solve problems which cannot be solved by single-layer perceptrons.

For implementation, I am using XOR dataset to verify the same principle.
XOR is chosen because it is a non-linearly separable problem and also requires hidden layers for successful learning.

Dataset Used:
- XOR Dataset

Evaluation Metric:
- Squared Error Reduction during training  
- Final prediction correctness

Verification Method:
- Observe continuous decrease in loss over iterations  
- Verify whether the network correctly predicts XOR outputs after training

Expected Result:
The neural network should gradually minimize error and successfully learn the XOR mapping through repeated backpropagation and weight updates.