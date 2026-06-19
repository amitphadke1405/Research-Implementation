import numpy as np

# XOR dataset
inputs = np.array([[0,0], [0,1], [1,0], [1,1]])

targets = np.array([[0],[1],[1],[0]])
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def derivative(x):
    return x * (1 - x)

np.random.seed(42)
input_weights = np.random.rand(2,2)      # input - hidden
hidden_weights = np.random.rand(2,1)     # hidden - output

learning_rate = 0.6
for i in range(45000):

    # forward pass
    hidden_values = np.dot(inputs, input_weights)
    hidden_output = sigmoid(hidden_values)

    output_values = np.dot(hidden_output, hidden_weights)
    final_output = sigmoid(output_values)

    error = targets - final_output   
    # backward pass
    output_change = error * derivative(final_output)

    hidden_error = np.dot(output_change, hidden_weights.T)
    hidden_change = hidden_error * derivative(hidden_output)

    # updated weights
    hidden_weights = hidden_weights + learning_rate * np.dot(hidden_output.T, output_change)

    input_weights = input_weights + learning_rate * np.dot(inputs.T, hidden_change)

    if i % 1000 == 0:
        loss = np.mean(error ** 2)
        print("Epoch:", i, "Loss:", loss)

print("\nTraining Finished\n")
print("Final Predictions:\n")

for i in range(len(inputs)):    #testing
    hidden = sigmoid(np.dot(inputs[i], input_weights))
    output = sigmoid(np.dot(hidden, hidden_weights))
    print(inputs[i], "-", output)