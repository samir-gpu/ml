from math import cos

# Parameters
step = 0.2
iterations = 100

# Function to generate output based on the input
def f(x):
    return 3 - 2*x + x**2 - 0.5*x**3
# Initialize strings for C++ vector output
output_string = "std::vector<double> output = {"
input_string = "std::vector<double> input = {"

# Generate test data
for i in range(iterations):
    x = i * step
    y = f(x)
    
    # Append to the input and output strings
    input_string += f"{x:.2f}, "
    output_string += f"{y:.2f}, "

# Remove the last comma and space, and close the vectors
input_string = input_string.rstrip(", ") + "};"
output_string = output_string.rstrip(", ") + "};"

with open("testdata.hpp", "w") as file:
    file.write("#pragma once\n#include<vector>\n" + input_string + '\n' + output_string)