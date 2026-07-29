#include "Boundaries.hpp"
#include <stdexcept>
#include <unordered_map>

// DEFINE the function logic here
BoundaryType get_boundary_enum(const std::string &input_string) {

  // The dictionary is hidden safely inside this function
  static const std::unordered_map<std::string, BoundaryType> boundary_map = {
      {"Vacuum", BoundaryType::Vacuum},
      {"Reflecting", BoundaryType::Reflecting},
      {"Periodic", BoundaryType::Periodic}};

  // Look up the string
  auto iterator = boundary_map.find(input_string);

  if (iterator != boundary_map.end()) {
    return iterator->second;
  } else {
    throw std::invalid_argument("ERROR: Unknown boundary condition '" +
                                input_string + "'");
  }
}