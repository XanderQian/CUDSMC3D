#pragma once
#include <yaml-cpp/yaml.h>
#include <map>
#include <string>
#include <vector>

// Shared end-to-end solver and HDF5 checks in test_axisymmetric.cpp.
namespace jet_fixture {
using Data = std::map<std::string, std::vector<double>>;
YAML::Node case4();
Data run_jet(YAML::Node spec);
} // namespace jet_fixture
