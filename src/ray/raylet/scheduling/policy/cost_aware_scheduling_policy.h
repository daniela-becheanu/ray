// Copyright 2025 The Ray Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//  http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <functional>
#include <limits>

#include "ray/raylet/scheduling/policy/scheduling_policy.h"

namespace ray {
namespace raylet_scheduling_policy {

/// Scheduling policy that selects the node with the minimum weighted cost:
///
///   cost(node) = alpha * norm_cpu(node) + beta * norm_mem(node)
///
/// where:
///   norm_cpu(node) = 1 - available_cpu / total_cpu  (in [0, 1])
///   norm_mem(node) = 1 - available_mem / total_mem  (in [0, 1])
///
/// Resources with zero total capacity contribute 0 to their term so that
/// CPU-only or memory-only nodes are handled gracefully.
///
/// Only nodes that are alive AND currently have enough *available* resources
/// to satisfy the request are considered.  Nodes with insufficient total
/// capacity (infeasible) are always skipped.
///
/// Default weights: alpha=0.7, beta=0.3.
class CostAwareSchedulingPolicy : public ISchedulingPolicy {
 public:
  CostAwareSchedulingPolicy(
      scheduling::NodeID local_node_id,
      const absl::flat_hash_map<scheduling::NodeID, Node> &nodes,
      std::function<bool(scheduling::NodeID)> is_node_alive)
      : local_node_id_(local_node_id),
        nodes_(nodes),
        is_node_alive_(is_node_alive) {}

  scheduling::NodeID Schedule(const ResourceRequest &resource_request,
                              SchedulingOptions options) override;

 private:
  // Default scheduling weights — used as fallback when the task makes no
  // measurable demand on either dimension (e.g. zero-resource tasks).
  // When the task *does* request resources, weights are computed dynamically
  // from the task's demand profile (see ComputeCost).
  static constexpr float kAlpha = 0.7f;  ///< Default weight for CPU utilization.
  static constexpr float kBeta  = 0.3f;  ///< Default weight for memory usage.

  // Small additive penalty applied when a node has pending object pulls.
  // Scheduling a task there risks stalling on argument delivery.
  static constexpr float kObjectPullPenalty = 0.05f;

  /// Compute the scalar cost for a node given its resource view and the task's
  /// resource request.  Lower cost → preferred node.
  ///
  /// Cost model:
  ///   1. Demand-adaptive weights: α/β are derived from the task's fractional
  ///      demand on each resource dimension so the cost signal tracks what the
  ///      task actually needs.
  ///   2. Quadratic (convex) penalty: squaring the utilization amplifies
  ///      differences near saturation, steering tasks away from near-full nodes.
  ///   3. Object-pull penalty: adds kObjectPullPenalty when the node has
  ///      queued object transfers that could delay task argument delivery.
  float ComputeCost(const NodeResources &node_resources,
                    const ResourceRequest &resource_request) const;

  /// Identifier of the local node.
  const scheduling::NodeID local_node_id_;
  /// Read-only reference to the cluster resource view maintained by
  /// ClusterResourceManager.
  const absl::flat_hash_map<scheduling::NodeID, Node> &nodes_;
  /// Callback that returns true if a node is alive (not dead/draining).
  std::function<bool(scheduling::NodeID)> is_node_alive_;
};

}  // namespace raylet_scheduling_policy
}  // namespace ray
