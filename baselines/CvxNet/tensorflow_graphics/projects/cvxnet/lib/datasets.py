# Copyright 2020 The TensorFlow Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Dataset implementations."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from os import path

import numpy as np
import tensorflow.compat.v1 as tf
import trimesh


def get_dataset(data_name, split, args):
  return dataset_dict[data_name](split, args)


def shapenet(split, args):
  """ShapeNet Dataset.

  Args:
    split: string, the split of the dataset, either "train" or "test".
    args: tf.app.flags.FLAGS, configurations.

  Returns:
    dataset: tf.data.Dataset, the shapenet dataset.
  """
  if args.data_dir is None:
    raise ValueError("Need to specify --data_dir when using --dataset=shapenet.")
  total_points = 100000
  data_dir = args.data_dir
  sample_bbx = args.sample_bbx
  if split != "train":
    sample_bbx = total_points
  sample_surf = args.sample_surf
  if split != "train":
    sample_surf = 0
  image_h = args.image_h
  image_w = args.image_w
  image_d = args.image_d
  n_views = args.n_views
  depth_h = args.depth_h
  depth_w = args.depth_w
  depth_d = args.depth_d
  batch_size = args.batch_size if split == "train" else 1
  dims = args.dims

  def _parser(example):
    fs = tf.parse_single_example(
        example,
        features={
            "rgb":
                tf.FixedLenFeature([n_views * image_h * image_w * image_d],
                                   tf.float32),
            "depth":
                tf.FixedLenFeature([depth_d * depth_h * depth_w], tf.float32),
            "bbox_samples":
                tf.FixedLenFeature([total_points * (dims + 1)], tf.float32),
            "surf_samples":
                tf.FixedLenFeature([total_points * (dims + 1)], tf.float32),
            "name":
                tf.FixedLenFeature([], tf.string),
        })
    fs["rgb"] = tf.reshape(fs["rgb"], [n_views, image_h, image_w, image_d])
    fs["depth"] = tf.reshape(fs["depth"], [depth_d, depth_h, depth_w, 1])
    fs["bbox_samples"] = tf.reshape(fs["bbox_samples"],
                                    [total_points, dims + 1])
    fs["surf_samples"] = tf.reshape(fs["surf_samples"],
                                    [total_points, dims + 1])
    return fs

  def _sampler(example):
    image = tf.gather(
        example["rgb"],
        tf.random.uniform((),
                          minval=0,
                          maxval=n_views if split == "train" else 1,
                          dtype=tf.int32),
        axis=0)
    image = tf.image.resize_bilinear(tf.expand_dims(image, axis=0), [224, 224])

    depth = example["depth"] / 1000.

    sample_points = []
    sample_labels = []

    if sample_bbx > 0:
      if split == "train":
        indices_bbx = tf.random.uniform([sample_bbx],
                                        minval=0,
                                        maxval=total_points,
                                        dtype=tf.int32)
        bbx_samples = tf.gather(example["bbox_samples"], indices_bbx, axis=0)
      else:
        bbx_samples = example["bbox_samples"]
      bbx_points, bbx_labels = tf.split(bbx_samples, [3, 1], axis=-1)
      sample_points.append(bbx_points)
      sample_labels.append(bbx_labels)

    if sample_surf > 0:
      indices_surf = tf.random.uniform([sample_surf],
                                       minval=0,
                                       maxval=total_points,
                                       dtype=tf.int32)
      surf_samples = tf.gather(example["surf_samples"], indices_surf, axis=0)
      surf_points, surf_labels = tf.split(surf_samples, [3, 1], axis=-1)
      sample_points.append(surf_points)
      sample_labels.append(surf_labels)

    points = tf.concat(sample_points, axis=0)
    point_labels = tf.cast(tf.concat(sample_labels, axis=0) <= 0., tf.float32)

    image = tf.reshape(image, [224, 224, image_d])
    depth = tf.reshape(depth, [depth_d, depth_h, depth_w])
    depth = tf.transpose(depth, [1, 2, 0])
    points = tf.reshape(points, [sample_bbx + sample_surf, 3])
    point_labels = tf.reshape(point_labels, [sample_bbx + sample_surf, 1])

    return {
        "image": image,
        "depth": depth,
        "point": points,
        "point_label": point_labels,
        "name": example["name"],
    }

  data_pattern = path.join(data_dir, "{}-{}-*".format(args.obj_class, split))
  data_files = tf.gfile.Glob(data_pattern)
  if not data_files:
    raise ValueError("{} did not match any files".format(data_pattern))
  file_count = len(data_files)
  filenames = tf.data.Dataset.list_files(data_pattern, shuffle=True)
  data = filenames.interleave(
      lambda x: tf.data.TFRecordDataset([x]),
      cycle_length=file_count,
      num_parallel_calls=tf.data.experimental.AUTOTUNE)

  data = data.map(_parser, num_parallel_calls=tf.data.experimental.AUTOTUNE)
  data = data.map(_sampler, num_parallel_calls=tf.data.experimental.AUTOTUNE)
  if split == "train":
    data = data.shuffle(batch_size * 5).repeat(-1)

  return data.batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)


def mesh(split, args):
  """Single-mesh dataset for overfitting CvxNet without latent encoding.

  Args:
    split: "train" or "test". Both use the same mesh.
    args: tf.app.flags.FLAGS, configurations.

  Returns:
    dataset: tf.data.Dataset yielding one mesh sampled into points+labels.
  """
  if not hasattr(args, "mesh_path") or args.mesh_path is None:
    raise ValueError("Need to specify --mesh_path when using --dataset=mesh.")

  sample_bbx = args.sample_bbx
  sample_surf = args.sample_surf
  dims = args.dims
  batch_size = args.batch_size if split == "train" else 1
  total_points = sample_bbx + sample_surf

  if dims != 3:
    raise ValueError("mesh dataset currently supports only --dims=3.")
  if total_points <= 0:
    raise ValueError("Need sample_bbx + sample_surf > 0.")

  mesh_obj = trimesh.load(args.mesh_path, force="mesh")
  if isinstance(mesh_obj, trimesh.Scene):
    mesh_obj = trimesh.util.concatenate(
        [g for g in mesh_obj.geometry.values()
         if isinstance(g, trimesh.Trimesh)])
  if not isinstance(mesh_obj, trimesh.Trimesh):
    raise ValueError("Failed to load a triangular mesh from {}".format(
        args.mesh_path))
  if mesh_obj.vertices.shape[0] == 0 or mesh_obj.faces.shape[0] == 0:
    raise ValueError("Loaded mesh is empty: {}".format(args.mesh_path))

  # Normalize to roughly unit box around origin to match CvxNet assumptions.
  vertices = mesh_obj.vertices.astype(np.float32)
  vmin = vertices.min(axis=0)
  vmax = vertices.max(axis=0)
  center = 0.5 * (vmin + vmax)
  scale = np.max(vmax - vmin)
  if scale < 1e-8:
    raise ValueError("Degenerate mesh with near-zero scale: {}".format(
        args.mesh_path))
  vertices = (vertices - center) / scale
  mesh_obj = trimesh.Trimesh(
      vertices=vertices, faces=mesh_obj.faces, process=False)

  # Precompute sampling pools once to avoid expensive mesh.contains() every step.
  bbx_pool_points = bbx_pool_labels = None
  if sample_bbx > 0:
    bbx_pool_size = max(200000, sample_bbx * 64)
    bbx_pool_points = np.random.uniform(
        low=-0.55, high=0.55, size=(bbx_pool_size, 3)).astype(np.float32)
    bbx_pool_labels = mesh_obj.contains(bbx_pool_points).astype(
        np.float32).reshape(-1, 1)

  surf_pool_points = None
  if sample_surf > 0:
    surf_pool_size = max(200000, sample_surf * 64)
    surf_pool_points, _ = trimesh.sample.sample_surface(mesh_obj, surf_pool_size)
    surf_pool_points = surf_pool_points.astype(np.float32)

  def _sample_generator():
    while True:
      pts = []
      lbl = []

      if sample_bbx > 0:
        bbx_idx = np.random.randint(0, bbx_pool_points.shape[0], sample_bbx)
        bbx_points = bbx_pool_points[bbx_idx]
        inside = bbx_pool_labels[bbx_idx]
        pts.append(bbx_points)
        lbl.append(inside)

      if sample_surf > 0:
        surf_idx = np.random.randint(0, surf_pool_points.shape[0], sample_surf)
        surf_points = surf_pool_points[surf_idx]
        # Surface points are treated as occupied.
        surf_labels = np.ones((sample_surf, 1), dtype=np.float32)
        pts.append(surf_points)
        lbl.append(surf_labels)

      points = np.concatenate(pts, axis=0).astype(np.float32)
      point_labels = np.concatenate(lbl, axis=0).astype(np.float32)

      # Shuffle each sample draw.
      idx = np.random.permutation(points.shape[0])
      points = points[idx]
      point_labels = point_labels[idx]

      # Keep keys compatible with existing training/eval code.
      image = np.zeros((224, 224, args.image_d), dtype=np.float32)
      depth = np.zeros((args.depth_h, args.depth_w, args.depth_d),
                       dtype=np.float32)
      name = np.array(("all-" + path.basename(args.mesh_path)).encode("utf-8"))

      yield {
          "image": image,
          "depth": depth,
          "point": points,
          "point_label": point_labels,
          "name": name,
      }

  output_types = {
      "image": tf.float32,
      "depth": tf.float32,
      "point": tf.float32,
      "point_label": tf.float32,
      "name": tf.string,
  }
  output_shapes = {
      "image": tf.TensorShape([224, 224, args.image_d]),
      "depth": tf.TensorShape([args.depth_h, args.depth_w, args.depth_d]),
      "point": tf.TensorShape([total_points, 3]),
      "point_label": tf.TensorShape([total_points, 1]),
      "name": tf.TensorShape([]),
  }

  data = tf.data.Dataset.from_generator(
      _sample_generator, output_types=output_types, output_shapes=output_shapes)

  if split == "train":
    data = data.repeat(-1)
  else:
    data = data.repeat(1)

  return data.batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)


dataset_dict = {
    "shapenet": shapenet,
    "mesh": mesh,
}
