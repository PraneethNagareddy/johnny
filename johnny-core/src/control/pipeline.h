#pragma once
// RT tick as a TREE of named nodes (Praneeth's design). A node is a group (has children) or a stage (a leaf).
// Execution order = depth-first tree order. Rules:
//  * every node may set enabled, every_n_ticks, budget_us and params; every_n_ticks and params inherit from the
//    parent unless overridden; effective enabled = parent.enabled AND self.enabled
//  * essential (E) leaves are fixed in code and ALWAYS run, every tick: disabling "safety" turns off only its
//    optional children, never joint_limits / estop / battery_cutoff (a warning is printed when config tries)
//  * timing is aggregated per node, so loop_stats shows group totals and leaves
//  * planned leaves (not implemented in this build) are listed so the tree is the full overview; they never run
#include <array>
#include <memory>
#include <optional>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "control/rate_loop.h"
#include "core/seqlock.h"

namespace johnny {

struct TickContext;

class IStage {
 public:
  virtual ~IStage() = default;
  virtual std::string_view name() const = 0;
  virtual bool essential() const = 0;
  virtual bool implemented() const { return true; }
  /// Stage-specific params (merged with the parents'). Called at configure time, never per tick.
  virtual void configure(const nlohmann::json& /*params*/) {}
  virtual void run(TickContext& ctx) = 0;
};

/// Plain-data stats of one node (published for loop_stats / telemetry).
struct StageStat {
  std::array<char, 40> path{};  ///< "safety.self_collision"
  std::int8_t depth = 0;
  bool group = false, essential = false, enabled = true, implemented = true;
  std::int32_t every_n = 1;
  float budget_us = 0, last_us = 0, mean_us = 0, p99_us = 0, max_us = 0;
  std::uint64_t runs = 0, skips = 0, over_budget = 0;
};
constexpr int kMaxStages = 48;
struct LoopStats {
  std::int32_t n = 0;
  std::array<StageStat, kMaxStages> nodes{};
  float tick_p99_us = 0, tick_mean_us = 0, tick_max_us = 0, period_us = 0;
  std::uint64_t ticks = 0, overruns = 0;
  nlohmann::json to_json() const;  ///< {"type": "loop_stats", "tick": {...}, "nodes": [...]} (Studio v2 / planner)
};

class Pipeline {
 public:
  using NodeId = int;
  static constexpr NodeId kRoot = 0;

  Pipeline();
  NodeId group(std::string_view name, NodeId parent = kRoot);
  NodeId add(std::unique_ptr<IStage> s, NodeId parent);

  /// Apply a config tree: {"name": "rt_loop", "children": [{"name": "safety", "enabled": true,
  /// "every_n_ticks": 1, "budget_us": 500, "params": {...}, "children": [...]}, ...]}. Returns warnings.
  std::vector<std::string> configure(const nlohmann::json& tree);
  void run(TickContext& ctx, std::uint64_t tick);

  std::size_t leaf_count() const;
  std::size_t enabled_leaf_count() const;  ///< leaves that will run (implemented and effectively enabled)
  LoopStats stats() const { return stats_.load(); }  ///< any thread
  void publish_stats(const LatencyHist& tick_hist, const RateLoop& rate);
  std::string heaviest_optional(int n = 3) const;
  std::string table() const;
  /// Effective params of a node (after inheritance), by path ("safety.self_collision").
  const nlohmann::json& params(std::string_view path) const;

 private:
  struct Node {
    std::string name, path;
    NodeId parent = -1;
    int depth = 0;
    std::vector<NodeId> children;
    std::unique_ptr<IStage> stage;  // leaf only
    // own config (from file)
    std::optional<bool> enabled;
    std::optional<int> every_n;
    double budget_us = 0;
    nlohmann::json own_params = nlohmann::json::object();
    // effective
    bool eff_enabled = true;
    int eff_every_n = 1;
    nlohmann::json eff_params = nlohmann::json::object();
    // stats
    LatencyHist hist;
    std::uint64_t runs = 0, skips = 0, over = 0;
    double last_us = 0;
    bool is_group() const { return !stage; }
    bool essential() const { return stage && stage->essential(); }
  };
  void apply(const nlohmann::json& j, NodeId id, std::vector<std::string>& warn);
  void resolve(NodeId id);
  bool run_node(NodeId id, TickContext& ctx, std::uint64_t tick);
  std::vector<NodeId> dfs() const;

  std::vector<std::unique_ptr<Node>> nodes_;
  Seqlock<LoopStats> stats_;
};

}  // namespace johnny
