#include <iostream>
#include <vector>
#include <iomanip>
#include "Eigen/Dense"

#include "testdata.hpp"

template<typename T> 
class LinearRegretion  {
    public:
    T mean_x;
    T mean_y;
    T slope;
    T intercept;
    std::vector<T> input;
    std::vector<T> output;

    LinearRegretion(std::vector<T> input, std::vector<T> output) {
        this->output = output;
        this->input = input;

        this->mean_x = this->calculate_mean(input);
        this->mean_y = this->calculate_mean(output);
        this->calculate_slope();
        this->calculate_intercept();
    }

    LinearRegretion(T intercept, T slope) {
        this->slope = slope;
        this->intercept = intercept;
    }

    T calculate_mean(const std::vector<T>& values) {
        T total = (T)0;
        size_t count = values.size();

        if (count == 0) {
            return 0;
        }

        for (const T& value : values) {
            total += value;
        }

        T mean = total / count;
        return mean;
    }

    void calculate_slope() {
        T numerator = 0;
        T denominator = 0;

        for(size_t i = 0; i<this->input.size(); ++i) {
            numerator += (this->input[i] - this->mean_x) * (this->output[i] - this->mean_y);
            denominator += (this->input[i] - this->mean_x) * (this->input[i] - this->mean_x);

        }
        this->slope = numerator/denominator;
    }

    void calculate_intercept() {
        this->intercept = this->mean_y - (this->slope * this->mean_x);
    }

    T linear_equation(T x) {
        return this->slope * x + this->intercept;
    }

    void printFunction() {
        std::cout << "Slope: " << this->slope << '\n'
                  << "Intercept: " << this->intercept << '\n'
                  << "f(x) = " << slope << "x + " << intercept;
    }
};

template<typename T>
class PolynomialRegression {
public:
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> X; // design matrix
    Eigen::Matrix<T, Eigen::Dynamic, 1> y;              // output vector
    Eigen::Matrix<T, Eigen::Dynamic, 1> beta;           // coefficients

    PolynomialRegression(const std::vector<T>& input, const std::vector<T>& output, unsigned int degree) {
        const size_t n = input.size();
        X = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Zero(n, degree + 1);
        y = Eigen::Matrix<T, Eigen::Dynamic, 1>(n);

        // Fill design matrix using std::pow
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j <= degree; ++j) {
                X(i,j) = std::pow(input[i], j);
            }
            y(i) = output[i];
        }
        this->fit();
    }

    // constructor used only for calculating using precomputed beta
    PolynomialRegression(Eigen::Matrix<T, Eigen::Dynamic, 1> beta) : beta(beta) {}

    void printFunction() {
        std::cout << "f(x) = ";
        std::cout << std::fixed << std::setprecision(9); // 4 decimal places
        for (int i = 0; i < beta.size(); ++i) {
            // print sign
            if (i > 0 && beta(i) >= 0) std::cout << " + ";
            else if (beta(i) < 0) std::cout << " - ";

            // print absolute value for negative numbers
            std::cout << std::abs(beta(i));

            if (i >= 1) std::cout << "x";
            if (i >= 2) std::cout << "^" << i;
        }
        std::cout << std::endl;
    }

    void fit() {
        beta = (X.transpose() * X).inverse() * X.transpose() * y;
    }

    T calculate(T x) {
        T result = 0;
        for (int i = 0; i < beta.size(); ++i) {
            result += beta(i) * std::pow(x, i);
        }
        return result;
    }
};

template<typename T>
class MultipleLinearRegression {
public:
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> X; // design matrix
    Eigen::Matrix<T, Eigen::Dynamic, 1> y;              // output vector
    Eigen::Matrix<T, Eigen::Dynamic, 1> beta;           // coefficients

    MultipleLinearRegression(const std::vector<std::vector<T>>& inputs, const std::vector<T>& outputs) {
        const size_t n = inputs.size();       // number of samples
        const size_t m = inputs[0].size();    // number of features

        // X = n x (m+1) (extra column for intercept)
        X = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Ones(n, m + 1);
        y = Eigen::Matrix<T, Eigen::Dynamic, 1>(n);

        // Fill X (skip col 0 because it’s already 1 for intercept)
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                X(i, j + 1) = inputs[i][j]; // shift by +1 because col0 is intercept
            }
            y(i) = outputs[i];
        }

        this->fit();
    }

    void fit() {
        // Normal Equation: beta = (X^T X)^-1 X^T y
        beta = (X.transpose() * X).inverse() * X.transpose() * y;
    }

    T predict(const std::vector<T>& features) {
        // features.size() must match number of feature columns (beta.size()-1)
        T result = beta(0); // intercept
        for (size_t j = 0; j < features.size(); ++j) {
            result += beta(j + 1) * features[j];
        }
        return result;
    }
    
    void printFunction() {
        int m = beta.size() - 1; // number of features
        
        // print function header with correct arguments
        std::cout << "f(";
        std::cout << std::fixed << std::setprecision(9); // 4 decimal places
        for (int j = 1; j <= m; ++j) {
            std::cout << "x" << j;
            if (j < m) std::cout << ", ";
        }
        std::cout << ") = ";

        // intercept (beta(0))
        std::cout << beta(0);

        // loop over features
        for (int j = 1; j <= m; ++j) {
            if (beta(j) >= 0) std::cout << " + ";
            else std::cout << " - ";

            T coef = std::abs(beta(j));
            if (coef != 1) std::cout << coef << "*"; // only print coef if not 1
            std::cout << "x" << j;
        }

        std::cout << std::endl;
    }

};

int main() {
    PolynomialRegression<double> l(input, output, 3);
    std::cout << l.calculate(1000.0f) << '\n';
    l.printFunction();;
    std::cout << std::endl;
}