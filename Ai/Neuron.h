#pragma once

#include "main.h"

class Neuron
{
public:
    vector<float> weights;
    float bias;
    float output;
    float delta;

    Neuron(int size);
    float activate(const vector<float>& inputs);
    friend float sigmoid(float x);
};

