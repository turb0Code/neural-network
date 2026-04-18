#include <iostream>
#include <ctime>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <string>

#include "Neuron.h"
#include "Layer.h"
#include "Network.h"


// ------ Activation ------
// funckja oceniająca czy aktywować neuron
float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// pochodna funckcji sigmoid
// y = sigmoid(x)
float sigmoid_derivative(float y) {
    return y * (1.0 - y);
}

vector<float> softmax(const std::vector<float>& x) {
    std::vector<float> result(x.size());
    float maxv = *std::max_element(x.begin(), x.end());

    float sum = 0.0f;
    for (float v : x) sum += std::exp(v - maxv);

    for (size_t i = 0; i < x.size(); i++)
        result[i] = std::exp(x[i] - maxv) / sum;

    return result;
}

// ------ Files managment ------
class Filea {
public:
    static void save_net(Network& net, int input_size) {
        std::ofstream file("weights.txt");
        file << input_size << std::endl;
        for (int layer = 0; layer < net.hidden_layers.size(); layer++) {
            file << net.hidden_layers[layer].neurons.size() << std::endl;
            for (int neuron = 0; neuron < net.hidden_layers[layer].neurons.size(); neuron++) {
                for (float w = 0; w < net.hidden_layers[layer].neurons[neuron].weights.size(); w++) {
                    file << net.hidden_layers[layer].neurons[neuron].weights[w] << std::endl;
                }
            }
        }
    }

    static void read_net_file() {
        std::ifstream file("weigths.txt");
        std::string value;

        while (std::getline(file, value)) {
            std::cout << value;
        }
    }
};


// ------ Net Settings ------
struct Settings {
    int first_layer_size = 2;
    std::vector<int> hidden_layers_size = { 6, 5, 3 };
    int output_size = 1;
    float learning_rate = 0.3;
    int epochs = 70000;
};


// ------ Data ------
struct Data {
    // input
    std::vector<std::vector<float>> X = {
        {0,0}, {0,1}, {1,0}, {1,1}
    };
    // output
    std::vector<std::vector<float>> Y = {
        {0}, {1}, {1}, {0}
    };
};


// ------ Main ------
int main() {
    srand(time(0));

    // // data
    Data data;

    // // net settings
    Settings settings;

    // // setup sieci
    Network network(settings.first_layer_size,
                    settings.hidden_layers_size,
                    settings.output_size,
                    settings.learning_rate);

    // // trening sieci
    network.train(data.X, data.Y, settings.epochs);

    // // test siec
    std::cout << "\n------\n\nNet test:\n";
    for (size_t i = 0; i < data.X.size(); i++) {
        auto output = network.forward(data.X[i]);
        std::cout << data.X[i][0] << " XOR " << data.X[i][1] << " = " << output[0] << std::endl;
    }

    File::save_net(network, 2);

    //File::read_net_file();
}
