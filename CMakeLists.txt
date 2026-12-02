cmake_minimum_required(VERSION 3.16)
project(OmniANN LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# The distance kernels use AVX-512 (F, BW, VNNI) and FMA; -march=native on an AVX-512 machine enables all of them.
option(OMNIANN_NATIVE "Compile with -march=native" ON)
find_package(OpenMP REQUIRED)

add_library(omniann_common INTERFACE)
target_include_directories(omniann_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(omniann_common INTERFACE -O3)
if (OMNIANN_NATIVE)
    target_compile_options(omniann_common INTERFACE -march=native)
else()
    target_compile_options(omniann_common INTERFACE -mavx512f -mavx512bw -mavx512vnni -mfma)
endif()
target_link_libraries(omniann_common INTERFACE OpenMP::OpenMP_CXX)

function(omniann_exe target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE omniann_common ${ARGN})
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)
endfunction()

# search
omniann_exe(omniann_search        src/omniann_search.cpp faiss openblas spdlog fmt)
# SUG (in-memory sparse graph): k-NN graph -> truncate + reverse edges + connectivity repair
omniann_exe(build_SUG         src/build_SUG.cpp faiss openblas spdlog fmt stdc++fs)
# SPG (SSD graph): search-based construction, in-degree boost, sharded build for billion scale
omniann_exe(build_spg_search  tools/build_spg_search.cpp)
omniann_exe(boost_indegree    tools/boost_indegree.cpp)
omniann_exe(shard_split       tools/shard_split.cpp)
omniann_exe(build_spg_shard   tools/build_spg_shard.cpp)
omniann_exe(boost_shard       tools/boost_shard.cpp)
omniann_exe(indegree_count    tools/indegree_count.cpp)
# SSD layout + in-memory sidecars
omniann_exe(pack_sectors      tools/pack_sectors.cpp)
omniann_exe(build_colocated   tools/build_colocated.cpp)
omniann_exe(build_sq4         tools/build_sq4.cpp)
omniann_exe(build_sqf         tools/build_sqf.cpp)
omniann_exe(build_entry       tools/build_entry.cpp)
omniann_exe(permute_sug       tools/permute_sug.cpp)
# low-memory variants
omniann_exe(build_sug_compact tools/build_sug_compact.cpp)
