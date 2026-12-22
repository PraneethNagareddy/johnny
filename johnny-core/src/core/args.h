#pragma once
// Minimal --flag / --key value parser for the tools (no dependency).
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace johnny {

class Args {
 public:
  Args(int argc, char** argv, std::set<std::string> flags) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument " + a);
      a = a.substr(2);
      if (flags.count(a)) {
        kv_[a].push_back("1");
      } else {
        if (i + 1 >= argc) throw std::invalid_argument("--" + a + " needs a value");
        kv_[a].push_back(argv[++i]);
      }
    }
  }
  bool has(const std::string& k) const { return kv_.count(k) > 0; }
  std::string str(const std::string& k, const std::string& def = "") const {
    return has(k) ? kv_.at(k).back() : def;
  }
  double num(const std::string& k, double def) const { return has(k) ? std::atof(kv_.at(k).back().c_str()) : def; }
  std::vector<std::string> all(const std::string& k) const { return has(k) ? kv_.at(k) : std::vector<std::string>{}; }

 private:
  std::map<std::string, std::vector<std::string>> kv_;
};

/// "1-18,20" -> {1..18, 20}
inline std::set<int> parse_id_list(const std::string& s) {
  std::set<int> out;
  std::size_t p = 0;
  while (p < s.size()) {
    std::size_t e = s.find(',', p);
    std::string tok = s.substr(p, e == std::string::npos ? std::string::npos : e - p);
    if (auto d = tok.find('-'); d != std::string::npos) {
      for (int i = std::stoi(tok.substr(0, d)); i <= std::stoi(tok.substr(d + 1)); ++i) out.insert(i);
    } else if (!tok.empty()) {
      out.insert(std::stoi(tok));
    }
    if (e == std::string::npos) break;
    p = e + 1;
  }
  return out;
}

}  // namespace johnny
