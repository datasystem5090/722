#include <CGAL/Simple_cartesian.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/boost/graph/split_graph_into_polylines.h>
#include <CGAL/extract_mean_curvature_flow_skeleton.h>
#include <CGAL/Polygon_mesh_processing/IO/polygon_mesh_io.h>

#include <boost/graph/graph_traits.hpp>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace PMP = CGAL::Polygon_mesh_processing;

using Kernel = CGAL::Simple_cartesian<double>;
using Point = Kernel::Point_3;
using Mesh = CGAL::Surface_mesh<Point>;
using Skeletonization = CGAL::Mean_curvature_flow_skeletonization<Mesh>;
using Skeleton = Skeletonization::Skeleton;
using Skel_vertex = boost::graph_traits<Skeleton>::vertex_descriptor;

enum class Output_format { obj, ply };

std::string format_name(Output_format format) {
  return format == Output_format::obj ? "obj" : "ply";
}

std::optional<Output_format> parse_format(const std::string& value) {
  if (value == "obj") {
    return Output_format::obj;
  }
  if (value == "ply") {
    return Output_format::ply;
  }
  return std::nullopt;
}

std::optional<std::size_t> parse_stride(const std::string& value) {
  try {
    std::size_t pos = 0;
    const unsigned long parsed = std::stoul(value, &pos);
    if (pos != value.size() || parsed == 0) {
      return std::nullopt;
    }
    return static_cast<std::size_t>(parsed);
  } catch (...) {
    return std::nullopt;
  }
}

std::string lowercase(std::string value) {
  for (char& ch : value) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return value;
}

std::optional<Output_format> infer_format_from_path(const std::string& path) {
  const std::string ext = lowercase(std::filesystem::path(path).extension().string());
  if (ext == ".obj") {
    return Output_format::obj;
  }
  if (ext == ".ply") {
    return Output_format::ply;
  }
  return std::nullopt;
}

std::string default_output_path(const std::string& input_path, Output_format format) {
  const std::filesystem::path input(input_path);
  const auto stem = input.stem().string();
  const std::string base = stem.empty() ? "skeleton" : stem;
  const auto output =
      input.parent_path() / (base + ".skeleton." + format_name(format));
  return output.string();
}

struct Polyline_collector {
  std::vector<std::vector<Skel_vertex>> polylines;
  std::vector<Skel_vertex> current;

  void start_new_polyline() { current.clear(); }

  void add_node(Skel_vertex v) { current.push_back(v); }

  void end_polyline() {
    if (!current.empty()) {
      polylines.push_back(current);
    }
  }
};

std::vector<Skel_vertex> sample_polyline(const std::vector<Skel_vertex>& polyline,
                                         std::size_t stride) {
  if (polyline.empty() || stride <= 1 || polyline.size() <= 2) {
    return polyline;
  }

  std::vector<Skel_vertex> sampled;
  sampled.reserve((polyline.size() + stride - 1) / stride + 1);

  for (std::size_t i = 0; i < polyline.size(); i += stride) {
    sampled.push_back(polyline[i]);
  }

  if (sampled.back() != polyline.back()) {
    sampled.push_back(polyline.back());
  }

  return sampled;
}

std::vector<std::vector<Skel_vertex>> sample_polylines(
    const std::vector<std::vector<Skel_vertex>>& polylines, std::size_t stride) {
  std::vector<std::vector<Skel_vertex>> sampled;
  sampled.reserve(polylines.size());

  for (const auto& polyline : polylines) {
    sampled.push_back(sample_polyline(polyline, stride));
  }

  return sampled;
}

std::vector<std::vector<Skel_vertex>> collect_polylines(const Skeleton& skeleton) {
  Polyline_collector collector;
  CGAL::split_graph_into_polylines(skeleton, collector);
  return collector.polylines;
}

void write_ply_header(std::ofstream& out, std::size_t count) {
  out << "ply\n";
  out << "format ascii 1.0\n";
  out << "comment CGAL mean-curvature-flow skeleton vertices\n";
  out << "element vertex " << count << '\n';
  out << "property double x\n";
  out << "property double y\n";
  out << "property double z\n";
  out << "end_header\n";
}

std::vector<Skel_vertex> collect_unique_vertices(
    const Skeleton& skeleton,
    const std::vector<std::vector<Skel_vertex>>& polylines) {
  const auto index_map = get(boost::vertex_index, skeleton);
  std::unordered_set<std::size_t> seen;
  std::vector<Skel_vertex> unique_vertices;

  for (const auto& polyline : polylines) {
    for (const auto v : polyline) {
      const auto index = static_cast<std::size_t>(get(index_map, v));
      if (seen.insert(index).second) {
        unique_vertices.push_back(v);
      }
    }
  }

  return unique_vertices;
}

void write_ply_vertices(const Skeleton& skeleton,
                        const std::vector<Skel_vertex>& sampled_vertices,
                        std::ofstream& out) {
  write_ply_header(out, sampled_vertices.size());

  for (const auto v : sampled_vertices) {
    const auto& p = skeleton[v].point;
    out << p.x() << " " << p.y() << " " << p.z() << '\n';
  }
}

void write_obj_polylines(const Skeleton& skeleton,
                         const std::vector<std::vector<Skel_vertex>>& polylines,
                         std::ofstream& out) {
  out << "# CGAL mean-curvature-flow skeleton\n";

  std::size_t next_vertex_index = 1;
  for (const auto& polyline : polylines) {
    std::vector<std::size_t> indices;
    indices.reserve(polyline.size());

    for (const auto v : polyline) {
      const auto& p = skeleton[v].point;
      out << "v " << p.x() << " " << p.y() << " " << p.z() << '\n';
      indices.push_back(next_vertex_index++);
    }

    if (indices.size() == 1) {
      out << "p " << indices.front() << '\n';
      continue;
    }

    out << "l";
    for (const auto index : indices) {
      out << " " << index;
    }
    out << '\n';
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0]
              << " input_mesh.{obj,stl,off,ply,ts,vtp}"
              << " [output.{obj,ply}] [--format obj|ply] [--stride N]\n";
    return 1;
  }

  if (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
    std::cout << "usage: " << argv[0]
              << " input_mesh.{obj,stl,off,ply,ts,vtp}"
              << " [output.{obj,ply}] [--format obj|ply] [--stride N]\n";
    return 0;
  }

  const std::string input_path = argv[1];
  std::optional<std::string> output_path_arg;
  std::optional<Output_format> format_arg;
  std::size_t stride = 1;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--format") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value after --format. Use obj or ply.\n";
        return 1;
      }
      format_arg = parse_format(argv[++i]);
      if (!format_arg) {
        std::cerr << "Unsupported format: " << argv[i]
                  << ". Use obj or ply.\n";
        return 1;
      }
      continue;
    }

    if (arg.rfind("--format=", 0) == 0) {
      format_arg = parse_format(arg.substr(9));
      if (!format_arg) {
        std::cerr << "Unsupported format: " << arg.substr(9)
                  << ". Use obj or ply.\n";
        return 1;
      }
      continue;
    }

    if (arg == "--stride") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value after --stride. Use an integer >= 1.\n";
        return 1;
      }
      const auto parsed = parse_stride(argv[++i]);
      if (!parsed) {
        std::cerr << "Unsupported stride: " << argv[i]
                  << ". Use an integer >= 1.\n";
        return 1;
      }
      stride = *parsed;
      continue;
    }

    if (arg.rfind("--stride=", 0) == 0) {
      const auto parsed = parse_stride(arg.substr(9));
      if (!parsed) {
        std::cerr << "Unsupported stride: " << arg.substr(9)
                  << ". Use an integer >= 1.\n";
        return 1;
      }
      stride = *parsed;
      continue;
    }

    if (!output_path_arg) {
      output_path_arg = arg;
      continue;
    }

    std::cerr << "Unexpected argument: " << arg << '\n';
    return 1;
  }

  const auto inferred_format =
      output_path_arg ? infer_format_from_path(*output_path_arg) : std::nullopt;
  const Output_format output_format =
      format_arg.value_or(inferred_format.value_or(Output_format::obj));

  if (format_arg && inferred_format && *format_arg != *inferred_format) {
    std::cerr << "Output path extension does not match --format "
              << format_name(*format_arg) << ": " << *output_path_arg << '\n';
    return 1;
  }

  const std::string output_path = output_path_arg
                                      ? *output_path_arg
                                      : default_output_path(input_path, output_format);

  Mesh mesh;
  if (!PMP::IO::read_polygon_mesh(input_path, mesh) || CGAL::is_empty(mesh) ||
      !CGAL::is_triangle_mesh(mesh)) {
    std::cerr << "Invalid mesh: failed to read, unsupported format, empty, or "
                 "not fully triangulated.\n";
    return 1;
  }

  Skeleton skeleton;
  CGAL::extract_mean_curvature_flow_skeleton(mesh, skeleton);
  const auto polylines = collect_polylines(skeleton);
  const auto sampled_polylines = sample_polylines(polylines, stride);
  const auto sampled_vertices = collect_unique_vertices(skeleton, sampled_polylines);

  std::ofstream out(output_path);
  if (!out) {
    std::cerr << "Failed to open output file: " << output_path << '\n';
    return 1;
  }

  if (output_format == Output_format::ply) {
    write_ply_vertices(skeleton, sampled_vertices, out);
  } else {
    write_obj_polylines(skeleton, sampled_polylines, out);
  }

  std::cout << "Skeleton vertices: " << boost::num_vertices(skeleton) << '\n';
  std::cout << "Skeleton edges: " << boost::num_edges(skeleton) << '\n';
  std::cout << "Output vertices written: "
            << (output_format == Output_format::ply
                    ? sampled_vertices.size()
                    : [&sampled_polylines]() {
                        std::size_t total = 0;
                        for (const auto& polyline : sampled_polylines) {
                          total += polyline.size();
                        }
                        return total;
                      }())
            << '\n';
  std::cout << "Stride: " << stride << '\n';
  std::cout << "Wrote: " << output_path << '\n';
  return 0;
}
