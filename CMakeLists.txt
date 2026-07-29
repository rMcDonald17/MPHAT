cmake_minimum_required(VERSION 3.16)
project(pic_sim LANGUAGES CXX)

# ==========================================
# CRITICAL: Force C++20 for Kokkos 5.1.1 Compatibility
# ==========================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF) # Clean ISO C++20

# ==========================================
# FETCH KOKKOS 5.1.1
# ==========================================
include(FetchContent)
FetchContent_Declare(
  Kokkos
  GIT_REPOSITORY https://github.com/kokkos/kokkos.git
  GIT_TAG 5.1.1 # <-- Updated from 4.1.00 to the latest stable 5.x release
)
FetchContent_MakeAvailable(Kokkos)

# Fetch the JSON parser library
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3 # Latest stable
)
FetchContent_MakeAvailable(json)

# CMake will automatically create the compile_commands.json file inside your build directory, "VS Code Proof"
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set the executable name as a variable
set(EXE_NAME PIC_v0)


# =================================================================
# 2. Set up your executable
# =================================================================
add_executable(${EXE_NAME} 
    src/main_PIC.cpp
    src/Boundaries.cpp
    src/InputParser.cpp
)

# Turn on Debug
#target_compile_options(${EXE_NAME} PRIVATE -g -O0)

# =================================================================
# 3. Target Configurations (Linking, Headers, and Compilation Flags)
# =================================================================
# Link Kokkos - This handles all GPU/CPU flags
# Add the JSON library to your executable
target_link_libraries(${EXE_NAME} 
    PRIVATE 
    Kokkos::kokkos 
    nlohmann_json::nlohmann_json
)

# Tells CMake/compiler where to find header files, etc.
target_include_directories(${EXE_NAME} PUBLIC include)



# =================================================================
# 1. Global Simulation Configurations & Options
# =================================================================
# Add an option that developers can toggle

option(ENABLE_DIAGNOSTICS "Compile with timing diagnostics printed to console" ON)

if(ENABLE_DIAGNOSTICS)
    target_compile_definitions(${EXE_NAME} PUBLIC ENABLE_DIAGNOSTICS)
endif()





option(BUILD_TESTS "Build unit tests" OFF)

if(BUILD_TESTS)
  enable_testing()

  add_executable(test_poisson tests/test_poisson.cpp)
  target_include_directories(test_poisson PRIVATE ${CMAKE_SOURCE_DIR}/include)
  target_link_libraries(test_poisson PRIVATE Kokkos::kokkos)
  add_test(NAME poisson COMMAND test_poisson)

  add_executable(test_scatter tests/test_scatter.cpp)
  target_include_directories(test_scatter PRIVATE ${CMAKE_SOURCE_DIR}/include)
  target_link_libraries(test_scatter PRIVATE Kokkos::kokkos)
  add_test(NAME scatter COMMAND test_scatter)
endif()