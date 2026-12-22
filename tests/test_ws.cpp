// WebSocket server/client (RFC 6455 handshake vectors, frames) and the planner endpoint's message handling.
#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "goals/planner_server.h"
#include "net/ws_server.h"

using namespace johnny;
using nlohmann::json;

TEST(Ws, HandshakeVectors) {
  EXPECT_EQ(base64(sha1_bytes("abc")), "qZk+NkcGgWq6PiVxeFDCbJzQ2J0=");
  EXPECT_EQ(ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");  // RFC 6455 §1.3
  EXPECT_EQ(base64("a"), "YQ==");
  EXPECT_EQ(base64("ab"), "YWI=");
}

TEST(Ws, EchoServerSmallAndLargeFramesAndBroadcast) {
  std::atomic<int> opened{0};
  WsServer* srv = nullptr;
  WsServer::Handlers h;
  h.on_open = [&](WsServer::ClientId) { ++opened; };
  h.on_text = [&](WsServer::ClientId c, const std::string& t) { srv->send(c, "echo:" + t); };
  WsServer s("127.0.0.1", 0, h);
  srv = &s;
  ASSERT_TRUE(s.start());
  WsClient a, b;
  ASSERT_TRUE(a.connect("127.0.0.1", s.port()));
  ASSERT_TRUE(b.connect("127.0.0.1", s.port()));
  std::string got;
  ASSERT_TRUE(a.send("hi"));
  ASSERT_TRUE(a.recv(got, 1000));
  EXPECT_EQ(got, "echo:hi");
  std::string big(3000, 'x');  // 16-bit length frames both ways
  ASSERT_TRUE(b.send(big));
  ASSERT_TRUE(b.recv(got, 1000));
  EXPECT_EQ(got, "echo:" + big);
  ASSERT_TRUE(a.send_fragmented("hello fragmented world", 5));  // text + 4 continuations
  ASSERT_TRUE(a.recv(got, 1000));
  EXPECT_EQ(got, "echo:hello fragmented world");
  for (int i = 0; i < 50 && s.clients() < 2; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(opened.load(), 2);
  s.broadcast("all");
  ASSERT_TRUE(a.recv(got, 1000));
  EXPECT_EQ(got, "all");
  ASSERT_TRUE(b.recv(got, 1000));
  EXPECT_EQ(got, "all");
  a.close();
  for (int i = 0; i < 50 && s.clients() > 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(s.clients(), 1u);
  s.stop();
}

TEST(Planner, MessagesOverTheWire) {
  std::vector<Command> posted;
  GoalManager gm(GoalConfig{}, {{"walk", false}, {"sit", true}, {"stand", false}, {"scoot_back", true}, {"scoot_fwd", true}},
                 [&](const Command& c) { posted.push_back(c); }, [] { return SkillStatus{}; },
                 [] { return JohnnyState{}; });
  PlannerServer ps(gm, "127.0.0.1", 0, [] { return json{{"posture", "standing"}}; }, {"walk", "sit"});
  ASSERT_TRUE(ps.start());
  WsClient c;
  ASSERT_TRUE(c.connect("127.0.0.1", ps.port()));
  // replies interleave with broadcast goal_status events: read until the wanted message
  auto rt = [&](json m, std::string want = "", std::string id = "") {
    c.send(m.dump());
    std::string t;
    for (int i = 0; i < 20; ++i) {
      if (!c.recv(t, 1000)) break;
      json r = json::parse(t);
      bool is_event = r["type"] == "goal_status";
      if (want.empty() ? !is_event : (r["type"] == want && (id.empty() || r.value("id", "") == id))) return r;
    }
    ADD_FAILURE() << "no reply to " << m.dump();
    return json();
  };
  EXPECT_EQ(rt({{"type", "hello"}, {"role", "planner"}})["type"], "hello_ack");
  EXPECT_EQ(rt({{"type", "hello"}, {"role", "operator"}})["type"], "error");
  EXPECT_EQ(rt({{"type", "ping"}, {"t", 1.5}})["t"], 1.5);
  json q = rt({{"type", "goal_submit"}, {"goal", {{"id", "g1"}, {"type", "skill"}, {"params", {{"skill", "scoot"}, {"direction", "forward"}}}}}}, "goal_status", "planner:g1");
  EXPECT_EQ(q["type"], "goal_status");
  EXPECT_EQ(q["id"], "planner:g1");
  json r = rt({{"type", "goal_submit"}, {"goal", {{"id", "g2"}, {"type", "skill"}, {"params", {{"skill", "scoot"}, {"direction", "up"}}}}}}, "goal_status", "planner:g2");
  EXPECT_EQ(r["status"], "rejected");
  json l = rt({{"type", "goal_list"}});
  EXPECT_EQ(l["type"], "goal_list");
  json st = rt({{"type", "state_get"}});
  EXPECT_EQ(st["type"], "state");
  EXPECT_EQ(st["posture"], "standing");
  EXPECT_EQ(rt({{"type", "nope"}})["type"], "error");
  EXPECT_EQ(rt({{"type", "goal_get"}, {"id", "g2"}})["status"], "rejected");
  ps.stop();
}

TEST(Planner, TokenGate) {
  GoalManager gm(GoalConfig{}, {{"walk", false}}, [](const Command&) {}, [] { return SkillStatus{}; },
                 [] { return JohnnyState{}; });
  PlannerServer ps(gm, "127.0.0.1", 0, nullptr, {"walk"});
  ps.set_token("s3cret");
  EXPECT_EQ(ps.handle(R"({"type":"goal_list"})", 0, 7)["error"], "send hello with the token first");
  EXPECT_EQ(ps.handle(R"({"type":"hello","role":"planner","token":"nope"})", 0, 7)["error"], "bad or missing token");
  EXPECT_EQ(ps.handle(R"({"type":"ping"})", 0, 7)["type"], "pong");  // allowed, but no heartbeat
  EXPECT_EQ(ps.handle(R"({"type":"hello","role":"planner","token":"s3cret"})", 0, 7)["type"], "hello_ack");
  EXPECT_EQ(ps.handle(R"({"type":"goal_list"})", 0, 7)["type"], "goal_list");
  EXPECT_EQ(ps.handle(R"({"type":"goal_list"})", 0, 8)["type"], "error");  // another client is not authorised
}
