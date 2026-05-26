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
///   cost(node) = alpha * norm_cpu(node)
///              + beta  * norm_mem(node)
///              + gamma * norm_queue(node)
///
/// where:
///   norm_cpu(node)   = 1 - available_cpu   / total_cpu    (in [0, 1])
///   norm_mem(node)   = 1 - available_mem   / total_mem    (in [0, 1])
///   norm_queue(node) = norm_cpu(node)  [proxy: CPU allocation ≈ running tasks]
///
/// Resources with zero total capacity contribute 0 to their term so that
/// CPU-only or memory-only nodes are handled gracefully.
///
/// Only nodes that are alive AND currently have enough *available* resources
/// to satisfy the request are considered.  Nodes with insufficient total
/// capacity (infeasible) are always skipped.
///
/// Default weights: alpha=0.5, beta=0.3, gamma=0.2.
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
  // Scheduling weights — kept as compile-time constants for the initial
  // implementation.  To make them user-configurable, add float fields to
  // CostAwareSchedulingStrategy in common.proto and thread them through
  // SchedulingOptions.
  static constexpr float kAlpha = 0.5f;  ///< Weight for CPU utilization.
  static constexpr float kBeta  = 0.3f;  ///< Weight for memory usage.
  static constexpr float kGamma = 0.2f;  ///< Weight for queue length proxy.

  /// Compute the scalar cost for a node given its current resource view.
  float ComputeCost(const NodeResources &node_resources) const;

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
