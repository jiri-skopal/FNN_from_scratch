#!/bin/bash
set -euo pipefail

echo "#################"
echo "    COMPILING    "
echo "#################"

g++ -Wall -std=c++17 -O3 -march=native -funroll-loops src/*.cpp -o network

echo "#################"
echo "     RUNNING     "
echo "#################"

./network
