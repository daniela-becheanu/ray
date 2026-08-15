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
    const NodeResources &node_resources,
    const ResourceRequest &resource_request) const {
  // ── normalized CPU utilization ─────────────────────────────────────────
  float norm_cpu = 0.0f;
  const double cpu_total =
      node_resources.total.Get(scheduling::ResourceID::CPU()).Double();
  if (cpu_total > 0.0) {
    const double avail =
        node_resources.available.Get(scheduling::ResourceID::CPU()).Double();
    norm_cpu = static_cast<float>(1.0 - avail / cpu_total);
  }

  // ── normalized memory usage ────────────────────────────────────────────
  float norm_mem = 0.0f;
  const double mem_total =
      node_resources.total.Get(scheduling::ResourceID::Memory()).Double();
  if (mem_total > 0.0) {
    const double avail =
        node_resources.available.Get(scheduling::ResourceID::Memory()).Double();
    norm_mem = static_cast<float>(1.0 - avail / mem_total);
  }

  // ── demand-adaptive weights ────────────────────────────────────────────
  // Express the task's request as a fraction of this node's total capacity
  // for each dimension.  Normalising these fractions gives weights that
  // reflect the task's actual resource profile: a CPU-heavy task gets a
  // high alpha (cares about CPU availability), a memory-heavy task gets a
  // high beta.  Falls back to kAlpha/kBeta when both demands are negligible
  // (e.g. zero-resource tasks).
  float alpha = kAlpha;
  float beta  = kBeta;
  {
    const float cpu_demand = (cpu_total > 0.0)
        ? static_cast<float>(
              resource_request.Get(scheduling::ResourceID::CPU()).Double() /
              cpu_total)
        : 0.0f;
    const float mem_demand = (mem_total > 0.0)
        ? static_cast<float>(
              resource_request.Get(scheduling::ResourceID::Memory()).Double() /
              mem_total)
        : 0.0f;
    const float total_demand = cpu_demand + mem_demand;
    if (total_demand > 1e-6f) {
      alpha = cpu_demand / total_demand;
      beta  = mem_demand / total_demand;
    }
  }

  // ── quadratic (convex) penalty ─────────────────────────────────────────
  // Squaring the utilization amplifies cost differences near saturation:
  // a node at 90 % incurs 4× the cost of a node at 45 %, whereas a linear
  // model would only give a 2× difference.  This steers tasks away from
  // near-saturated nodes much more aggressively than the linear form.
  float cost = alpha * norm_cpu * norm_cpu + beta * norm_mem * norm_mem;

  // ── object-pull backpressure ───────────────────────────────────────────
  // A node with queued object pulls is waiting on network transfers; a task
  // scheduled there will stall on argument delivery.  Add a small penalty
  // so the scheduler prefers nodes that are ready to execute immediately.
  if (node_resources.object_pulls_queued) {
    cost += kObjectPullPenalty;
  }

  return cost;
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

    const float cost = ComputeCost(node_resources, resource_request);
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
