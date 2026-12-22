#include "control/pipeline.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>

namespace johnny {

Pipeline::Pipeline() {
  auto root = std::make_unique<Node>();
  root->name = root->path = "rt_loop";
  nodes_.push_back(std::move(root));
}

Pipeline::NodeId Pipeline::group(std::string_view name, NodeId parent) {
  auto n = std::make_unique<Node>();
  n->name = std::string(name);
  n->parent = parent;
  n->depth = nodes_[parent]->depth + 1;
  n->path = parent == kRoot ? n->name : nodes_[parent]->path + "." + n->name;
  NodeId id = static_cast<NodeId>(nodes_.size());
  if (id >= kMaxStages) throw std::runtime_error("pipeline: too many nodes");
  nodes_[parent]->children.push_back(id);
  nodes_.push_back(std::move(n));
  resolve(kRoot);
  return id;
}

Pipeline::NodeId Pipeline::add(std::unique_ptr<IStage> s, NodeId parent) {
  NodeId id = group(s->name(), parent);
  nodes_[id]->stage = std::move(s);
  resolve(kRoot);
  return id;
}

void Pipeline::apply(const nlohmann::json& j, NodeId id, std::vector<std::string>& warn) {
  Node& n = *nodes_[id];
  if (j.contains("enabled")) n.enabled = j["enabled"].get<bool>();
  if (j.contains("every_n_ticks")) n.every_n = std::max(1, j["every_n_ticks"].get<int>());
  if (j.contains("budget_us")) n.budget_us = j["budget_us"].get<double>();
  if (j.contains("params")) n.own_params = j["params"];
  if (n.essential() && ((n.enabled && !*n.enabled) || (n.every_n && *n.every_n != 1)))
    warn.push_back("rt_loop: '" + n.path + "' is essential: it always runs every tick (config ignored)");
  if (n.stage && !n.stage->implemented() && n.enabled.value_or(false))
    warn.push_back("rt_loop: '" + n.path +
                   "' is not available in this run (planned, or it needs its model: --collision-model / --kinematics)");
  if (!j.contains("children")) return;
  for (auto& c : j["children"]) {
    std::string cname = c.at("name");
    auto it = std::find_if(n.children.begin(), n.children.end(), [&](NodeId k) { return nodes_[k]->name == cname; });
    if (it == n.children.end()) {
      warn.push_back("rt_loop: unknown node '" + (id == kRoot ? cname : n.path + "." + cname) + "': ignored");
      continue;
    }
    apply(c, *it, warn);
  }
}

void Pipeline::resolve(NodeId id) {
  Node& n = *nodes_[id];
  if (n.parent < 0) {
    n.eff_enabled = n.enabled.value_or(true);
    n.eff_every_n = n.every_n.value_or(1);
    n.eff_params = n.own_params;
  } else {
    const Node& p = *nodes_[n.parent];
    n.eff_enabled = p.eff_enabled && n.enabled.value_or(true);
    n.eff_every_n = n.every_n.value_or(p.eff_every_n);
    n.eff_params = p.eff_params;
    n.eff_params.merge_patch(n.own_params);
  }
  if (n.essential()) {
    n.eff_enabled = true;
    n.eff_every_n = 1;
  }
  if (n.stage && !n.stage->implemented()) n.eff_enabled = false;
  for (NodeId c : n.children) resolve(c);
}

std::vector<std::string> Pipeline::configure(const nlohmann::json& tree) {
  std::vector<std::string> warn;
  apply(tree, kRoot, warn);
  resolve(kRoot);
  for (auto& n : nodes_)
    if (n->stage) n->stage->configure(n->eff_params);
  return warn;
}

bool Pipeline::run_node(NodeId id, TickContext& ctx, std::uint64_t tick) {
  Node& n = *nodes_[id];
  bool ran = false;
  Nanos t = now_ns();
  if (n.stage) {
    if (n.eff_enabled && tick % static_cast<std::uint64_t>(n.eff_every_n) == 0) {
      n.stage->run(ctx);
      ran = true;
    }
  } else {
    for (NodeId c : n.children) ran |= run_node(c, ctx, tick);
  }
  if (!ran) {
    ++n.skips;
    return false;
  }
  Nanos d = now_ns() - t;
  n.hist.record(d);
  n.last_us = ns_to_us(d);
  ++n.runs;
  if (n.budget_us > 0 && n.last_us > n.budget_us) ++n.over;
  return true;
}

void Pipeline::run(TickContext& ctx, std::uint64_t tick) {
  for (NodeId c : nodes_[kRoot]->children) run_node(c, ctx, tick);
}

std::vector<Pipeline::NodeId> Pipeline::dfs() const {
  std::vector<NodeId> out;
  std::function<void(NodeId)> walk = [&](NodeId id) {
    if (id != kRoot) out.push_back(id);
    for (NodeId c : nodes_[id]->children) walk(c);
  };
  walk(kRoot);
  return out;
}

std::size_t Pipeline::leaf_count() const {
  return static_cast<std::size_t>(std::count_if(nodes_.begin(), nodes_.end(), [](auto& n) { return n->stage != nullptr; }));
}

std::size_t Pipeline::enabled_leaf_count() const {
  return static_cast<std::size_t>(
      std::count_if(nodes_.begin(), nodes_.end(), [](auto& n) { return n->stage && n->eff_enabled; }));
}

const nlohmann::json& Pipeline::params(std::string_view path) const {
  static const nlohmann::json empty = nlohmann::json::object();
  for (auto& n : nodes_)
    if (n->path == path) return n->eff_params;
  return empty;
}

void Pipeline::publish_stats(const LatencyHist& tick_hist, const RateLoop& rate) {
  LoopStats s;
  auto order = dfs();
  s.n = static_cast<std::int32_t>(order.size());
  for (std::size_t i = 0; i < order.size(); ++i) {
    const Node& n = *nodes_[order[i]];
    StageStat& o = s.nodes[i];
    std::memcpy(o.path.data(), n.path.data(), std::min(n.path.size(), o.path.size() - 1));
    o.depth = static_cast<std::int8_t>(n.depth);
    o.group = n.is_group();
    o.essential = n.essential();
    o.enabled = n.eff_enabled;
    o.implemented = !n.stage || n.stage->implemented();
    o.every_n = n.eff_every_n;
    o.budget_us = static_cast<float>(n.budget_us);
    o.last_us = static_cast<float>(n.last_us);
    o.mean_us = static_cast<float>(n.hist.mean_us());
    o.p99_us = static_cast<float>(n.hist.percentile_us(0.99));
    o.max_us = static_cast<float>(n.hist.max_us());
    o.runs = n.runs;
    o.skips = n.skips;
    o.over_budget = n.over;
  }
  s.tick_p99_us = static_cast<float>(tick_hist.percentile_us(0.99));
  s.tick_mean_us = static_cast<float>(tick_hist.mean_us());
  s.tick_max_us = static_cast<float>(tick_hist.max_us());
  s.period_us = static_cast<float>(ns_to_us(rate.period()));
  s.ticks = rate.ticks();
  s.overruns = rate.overruns();
  stats_.store(s);
}

std::string Pipeline::heaviest_optional(int k) const {
  std::vector<std::pair<double, std::string>> v;
  for (auto& n : nodes_)
    if (n->stage && !n->essential() && n->eff_enabled) v.emplace_back(n->hist.percentile_us(0.99), n->path);
  std::sort(v.rbegin(), v.rend());
  std::string out;
  for (int i = 0; i < k && i < static_cast<int>(v.size()); ++i) {
    char b[80];
    std::snprintf(b, sizeof b, "%s%s %.0fus", i ? ", " : "", v[i].second.c_str(), v[i].first);
    out += b;
  }
  return out.empty() ? "none" : out;
}

std::string Pipeline::table() const {
  LoopStats s = stats();
  std::string out;
  char b[220];
  std::snprintf(b, sizeof b, "RT loop: %zu stages, %zu enabled, budget %.1f ms, tick mean %.2f p99 %.2f max %.2f ms\n",
                leaf_count(), enabled_leaf_count(), s.period_us / 1e3, s.tick_mean_us / 1e3, s.tick_p99_us / 1e3,
                s.tick_max_us / 1e3);
  out += b;
  out += "  node                              E  state    1/n  runs     skips    mean_us  p99_us   max_us  over\n";
  for (int i = 0; i < s.n; ++i) {
    const StageStat& t = s.nodes[i];
    std::string name = std::string(2 * (t.depth - 1), ' ') + std::string(t.path.data()).substr(
                                                                  std::string(t.path.data()).rfind('.') + 1);
    if (t.group) name += "/";
    const char* state = !t.implemented ? "planned" : t.enabled ? "on" : "off";
    std::snprintf(b, sizeof b, "  %-33s %c  %-8s %-4d %-8llu %-8llu %8.1f %7.1f %8.1f  %llu\n", name.c_str(),
                  t.essential ? 'E' : '-', state, t.every_n, static_cast<unsigned long long>(t.runs),
                  static_cast<unsigned long long>(t.skips), t.mean_us, t.p99_us, t.max_us,
                  static_cast<unsigned long long>(t.over_budget));
    out += b;
  }
  return out;
}

nlohmann::json LoopStats::to_json() const {
  nlohmann::json nodes = nlohmann::json::array();
  for (int i = 0; i < n; ++i) {
    const StageStat& x = this->nodes[static_cast<std::size_t>(i)];
    nlohmann::json j{{"path", std::string(x.path.data())}, {"depth", x.depth}, {"group", x.group},
                     {"enabled", x.enabled}, {"every_n", x.every_n}};
    if (!x.group) {
      j["essential"] = x.essential;
      j["implemented"] = x.implemented;
      j["budget_us"] = x.budget_us;
      j["last_us"] = x.last_us;
      j["mean_us"] = x.mean_us;
      j["p99_us"] = x.p99_us;
      j["max_us"] = x.max_us;
      j["runs"] = x.runs;
      j["skips"] = x.skips;
      j["over_budget"] = x.over_budget;
    }
    nodes.push_back(std::move(j));
  }
  return {{"type", "loop_stats"},
          {"tick", {{"mean_us", tick_mean_us}, {"p99_us", tick_p99_us}, {"max_us", tick_max_us},
                    {"period_us", period_us}, {"ticks", ticks}, {"overruns", overruns}}},
          {"nodes", nodes}};
}

}  // namespace johnny
