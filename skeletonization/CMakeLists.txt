cmake_minimum_required(VERSION 3.16)

project(cgal_skeleton LANGUAGES CXX)

find_package(CGAL REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
include(CGAL_Eigen3_support)

add_executable(skel skel.cpp)
target_compile_features(skel PRIVATE cxx_std_17)
target_link_libraries(skel PRIVATE CGAL::CGAL)

if(TARGET CGAL::Eigen3_support)
  target_link_libraries(skel PRIVATE CGAL::Eigen3_support)
else()
  message(FATAL_ERROR "CGAL Eigen3 support was not found.")
endif()
