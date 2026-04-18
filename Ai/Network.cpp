#include "Network.h"

Network::Network(int input_size, vector<int> hidden_layers_size, int output_size, float learning_rate) : output(output_size, hidden_layers_size.back()), learning_rate(learning_rate) {
    Layer first_hidden = Layer(hidden_layers_size[0], input_size);
    hidden_layers.push_back(first_hidden);
    for (int layer = 1; layer < hidden_layers_size.size(); layer++) {
        hidden_layers.push_back(Layer(hidden_layers_size[layer], hidden_layers_size[layer - 1]));
    }
}

vector<float> Network::forward(const vector<float>& inputs) {
    auto hidden_outputs = hidden_layers[0].forward(inputs);
    for (int layer = 1; layer < hidden_layers.size(); layer++) {
        hidden_outputs = hidden_layers[layer].forward(hidden_outputs);
    }
    return output.forward(hidden_outputs);
}

// funkcja do trenowania sieci
// X - dane wejœciowe
// Y - spodziewane dane wyjœciowe
// epochs - epoki
void Network::train(const vector<vector<float>>& X, const vector<vector<float>>& Y, int epochs) {
    for (int e = 0; e < epochs; e++) {
        float total_error = 0.0;  // ca³kowity b³¹d sieci

        for (size_t i = 0; i < X.size(); i++) {

            // ---- forward ----
            auto hidden_outputs = hidden_layers[0].forward(X[i]);  // obliczanie wyjœæ warstwy hidden
            for (int layer = 1; layer < hidden_layers.size(); layer++) {
                hidden_outputs = hidden_layers[layer].forward(hidden_outputs);  // propagacja do kolejnych warsstw hidden
            }
            auto final_outputs = output.forward(hidden_outputs);  // obliczanie wyjœæ warstwy output

            // ---- calculate error ----
            for (size_t j = 0; j < output.neurons.size(); j++) {
                float error = Y[i][j] - final_outputs[j];  // oblicza ró¿nice miêdzy wyjœciem neuronów w ostatniej warstwie a przewidywaniem
                total_error += error * error;  // dodaje kwadrat to ca³ego b³êdu
                output.neurons[j].delta = error * sigmoid_derivative(final_outputs[j]);  // zmienia wartoœæ delty neuronu w outputcie
            }

            // ---- calculate hidden layer error ----
            Layer& hidden = hidden_layers.back();
            for (size_t j = 0; j < hidden.neurons.size(); j++) {
                float error = 0.0;
                for (size_t k = 0; k < output.neurons.size(); k++) {
                    error += output.neurons[k].weights[j] * output.neurons[k].delta;  // do erroru dodaje wagê neuronu warstwy wy¿ej i jego deltê
                }
                hidden_layers.back().neurons[j].delta = error * sigmoid_derivative(hidden.outputs[j]);  // ustawia deltê neuronu jako error * pochoda sigmoid od wyjœcia hidden
            }

            for (int layer = hidden_layers.size() - 2; layer >= 0; layer--)
            {
                Layer& hidden = hidden_layers[layer];
                for (size_t j = 0; j < hidden.neurons.size(); j++) {
                    float error = 0.0;
                    for (size_t k = 0; k < hidden_layers[layer + 1].neurons.size(); k++) {
                        error += hidden_layers[layer + 1].neurons[k].weights[j] * hidden_layers[layer + 1].neurons[k].delta;  // do erroru dodaje wagê neuronu warstwy wy¿ej i jego deltê
                    }
                    hidden_layers[layer].neurons[j].delta = error * sigmoid_derivative(hidden.outputs[j]);  // ustawia deltê neuronu jako error * pochoda sigmoid od wyjœcia hidden
                }
            }

            // ---- update output weights ----
            for (size_t j = 0; j < output.neurons.size(); j++) {
                for (size_t k = 0; k < hidden_layers.back().neurons.size(); k++) {
                    output.neurons[j].weights[k] += learning_rate * output.neurons[j].delta * hidden_layers.back().outputs[k];  // dodaje do wag wyjœcia tempo uczenia * delta * wyjœcie neuronu wastwy wczeœniej
                }
                output.neurons[j].bias += learning_rate * output.neurons[j].delta;  // zmiennia bias neuronów w wyjœciu
            }

            // ---- update hidden layer weights ----
            for (int layer = 0; layer < hidden_layers.size(); layer++) {
                Layer& hidden = hidden_layers[layer];
                const std::vector<float>& inputs = (layer == 0) ? X[i] : hidden_layers[layer - 1].outputs;

                for (size_t j = 0; j < hidden.neurons.size(); j++) {
                    for (size_t k = 0; k < inputs.size(); k++) {
                        hidden_layers[layer].neurons[j].weights[k] += learning_rate * hidden.neurons[j].delta * inputs[k];  // zmienia wagi o tempo uczenia * delta neuronu * dane czyli warstwa wczeœniej
                    }
                    hidden_layers[layer].neurons[j].bias += learning_rate * hidden.neurons[j].delta;  // zmienia bias neuronów w hidden
                }
            }

        }

        if (e % 1000 == 0) {
            std::cout << "Epoch" << e << "  ---  Error: " << total_error << std::endl;
        }
    }
}