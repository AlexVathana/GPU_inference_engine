#pragma once
#include <vector>
#include <cstddef>
using namespace std;

struct MLPConfig {
    size_t in_dim;
    size_t hidden_dim;
    size_t out_dim;
};

class MLP {
    public:
        MLP(const MLPConfig& cfg);

        void init_random(unsigned seed = 123);

        void forward(const vector<float>& input, size_t N, vector<float>& output);
        void forward_cpu(const vector<float>& input,
                 size_t N,
                 vector<float>& output);


        const vector<float>& W1() const {return w1_;}
        const vector<float>& b1() const {return b1_;}
        const vector<float>& W2() const {return w2_;}
        const vector<float>& b2() const {return b2_;}

    private:
        MLPConfig cfg;
        vector<float> w1_;
        vector<float> b1_;
        vector<float> w2_;
        vector<float> b2_;
       
};
