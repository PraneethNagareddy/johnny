#include "collision/self_collision.h"

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace johnny {

struct SelfCollisionChecker::Impl {
  mjModel* m = nullptr;
  mjData* d = nullptr;
  std::array<int, kNumJoints> qadr{};
  std::vector<int> link_of_body;
  ~Impl() {
    if (d) mj_deleteData(d);
    if (m) mj_deleteModel(m);
  }
};

std::unique_ptr<SelfCollisionChecker> SelfCollisionChecker::load(const std::string& xml) {
  char err[1000] = "";
  mjModel* m = mj_loadXML(xml.c_str(), nullptr, err, sizeof err);
  if (!m) throw std::runtime_error("mujoco: cannot load " + xml + ": " + err);
  std::unique_ptr<SelfCollisionChecker> c(new SelfCollisionChecker());
  c->impl_ = std::make_unique<Impl>();
  Impl& I = *c->impl_;
  I.m = m;
  I.d = mj_makeData(m);
  for (int j = 0; j < kNumJoints; ++j) {
    std::string name(kMjcfJointNames[j]);
    int id = mj_name2id(m, mjOBJ_JOINT, name.c_str());
    if (id < 0) throw std::runtime_error("mujoco: joint '" + name + "' not in " + xml);
    I.qadr[j] = m->jnt_qposadr[id];
  }
  // link of body: nearest ancestor (inclusive) that has a joint; bodies above every joint map to the root body
  I.link_of_body.resize(m->nbody);
  for (int b = 0; b < m->nbody; ++b) {
    int x = b;
    while (x > 0 && m->body_jntnum[x] == 0 && m->body_parentid[x] > 0) x = m->body_parentid[x];
    // a free-joint root counts as "base": bodies welded to it map to it
    I.link_of_body[b] = x;
  }
  c->hits_.reserve(64);
  return c;
}

SelfCollisionChecker::~SelfCollisionChecker() = default;

std::string_view SelfCollisionChecker::link_name(int body) const {
  const char* n = mj_id2name(impl_->m, mjOBJ_BODY, body);
  return n ? n : "?";
}

int SelfCollisionChecker::check(const std::array<double, kNumJoints>& q, double margin) {
  Impl& I = *impl_;
  mjModel* m = I.m;
  mjData* d = I.d;
  for (int i = 0; i < m->nq; ++i) d->qpos[i] = m->qpos0[i];
  for (int j = 0; j < kNumJoints; ++j) d->qpos[I.qadr[j]] = q[j];
  mj_kinematics(m, d);
  mj_collision(m, d);
  hits_.clear();
  min_dist_ = 0;
  for (int i = 0; i < d->ncon; ++i) {
    const mjContact& c = d->contact[i];
    if (c.dist >= -margin) continue;
    int a = I.link_of_body[m->geom_bodyid[c.geom[0]]], b = I.link_of_body[m->geom_bodyid[c.geom[1]]];
    if (a == b) continue;
    if (a > b) std::swap(a, b);
    auto it = std::find_if(hits_.begin(), hits_.end(), [&](const Hit& h) { return h.link_a == a && h.link_b == b; });
    if (it == hits_.end()) {
      if (hits_.size() < hits_.capacity()) hits_.push_back({a, b, c.dist});
    } else {
      it->dist = std::min(it->dist, static_cast<double>(c.dist));
    }
    min_dist_ = std::min(min_dist_, static_cast<double>(c.dist));
  }
  return static_cast<int>(hits_.size());
}

std::string SelfCollisionChecker::describe() const {
  std::string s;
  char b[160];
  for (auto& h : hits_) {
    std::snprintf(b, sizeof b, "%s%s|%s %.1fmm", s.empty() ? "" : ", ", std::string(link_name(h.link_a)).c_str(),
                  std::string(link_name(h.link_b)).c_str(), h.dist * 1e3);
    s += b;
  }
  return s;
}

}  // namespace johnny
