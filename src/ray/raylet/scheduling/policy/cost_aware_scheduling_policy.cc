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

#include "ray/raylet/scheduling/policy/cost_aware_scheduling_policy.h"

#include <limits>

#include "ray/common/scheduling/scheduling_ids.h"
#include "ray/util/logging.h"

namespace ray {
namespace raylet_scheduling_policy {

float CostAwareSchedulingPolicy::ComputeCost(
    const NodeResources &node_resources) const {
  // ── normalized CPU utilization ─────────────────────────────────────────
  float norm_cpu = 0.0f;
  {
    const double total =
        node_resources.total.Get(scheduling::ResourceID::CPU()).Double();
    if (total > 0.0) {
      const double avail =
          node_resources.available.Get(scheduling::ResourceID::CPU()).Double();
      norm_cpu = static_cast<float>(1.0 - avail / total);
    }
  }

  // ── normalized memory usage ────────────────────────────────────────────
  float norm_mem = 0.0f;
  {
    const double total =
        node_resources.total.Get(scheduling::ResourceID::Memory()).Double();
    if (total > 0.0) {
      const double avail =
          node_resources.available.Get(scheduling::ResourceID::Memory()).Double();
      norm_mem = static_cast<float>(1.0 - avail / total);
    }
  }

  // ── normalized queue length (proxy) ───────────────────────────────────
  // True per-node queue depth is not propagated in NodeResources today.
  // We approximate it with the CPU allocation fraction, which correlates
  // with the number of concurrently running tasks on the node.
  // To replace this with a real count, add a `pending_tasks_count` field to
  // NodeResources and populate it in the ResourceViewSyncMessage heartbeat.
  const float norm_queue = norm_cpu;

  return kAlpha * norm_cpu + kBeta * norm_mem + kGamma * norm_queue;
}

scheduling::NodeID CostAwareSchedulingPolicy::Schedule(
    const ResourceRequest &resource_request, SchedulingOptions options) {
  RAY_CHECK(options.scheduling_type_ == SchedulingType::COST_AWARE)
      << "CostAwareSchedulingPolicy requires scheduling_type == COST_AWARE";

  scheduling::NodeID best_node = scheduling::NodeID::Nil();
  float best_cost = std::numeric_limits<float>::max();

  for (const auto &[node_id, node] : nodes_) {
    // Skip dead nodes.
    if (!is_node_alive_(node_id)) {
      continue;
    }

    // Respect the avoid_local_node flag (set during forced spillback).
    if (options.avoid_local_node_ && node_id == local_node_id_) {
      continue;
    }

    const NodeResources &node_resources = node.GetLocalView();

    // Hard feasibility check: total capacity must cover the request.
    if (!node_resources.IsFeasible(resource_request)) {
      continue;
    }

    // Availability check: node must have enough resources *right now*.
    // We pass ignore_pull_manager_at_capacity=true for the local node so that
    // a local node whose pull manager is busy is still eligible — the task
    // will be spilled from the waiting queue if arguments cannot be pulled,
    // matching the behaviour of HybridSchedulingPolicy.
    const bool ignore_pull_mgr = (node_id == local_node_id_);
    if (!node_resources.IsAvailable(resource_request, ignore_pull_mgr)) {
      continue;
    }

    const float cost = ComputeCost(node_resources);
    RAY_LOG(DEBUG) << "CostAware node=" << node_id.ToInt() << " cost=" << cost;

    // Lower cost wins; break ties deterministically by node ID (smaller wins).
    if (cost < best_cost || (cost == best_cost && node_id < best_node)) {
      best_cost = cost;
      best_node = node_id;
    }
  }

  RAY_LOG(DEBUG) << "CostAware selected node=" << best_node.ToInt()
                 << " cost=" << best_cost;
  return best_node;
}

}  // namespace raylet_scheduling_policy
}  // namespace ray
