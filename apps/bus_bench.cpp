// johnny-bus-bench: measures the servo bus cycle the 50 Hz loop depends on.
//   johnny-bus-bench --port /dev/ttyACM0 --ids 1-18 --exclude 12 --cycles 500
//   johnny-bus-bench --mock --ids 1-18
// Per cycle: SYNC_READ pos+speed (56..59) for all ids [+ slow read 60..70 for 3 ids] + SYNC_WRITE goal = the
// position just read (harmless: goal tracks present, torque is never touched).
// Also dumps, once per servo, the registers that matter for sim2real: return delay (7), P/D/I (21-23),
// acceleration (41), goal speed (46), torque enable (40), firmware version.
// Do not run while johnny-agent owns the bus: `sudo systemctl stop johnny-agent` first.
#include <cstdio>
#include <memory>
#include <vector>

#include "bus/mock_sts.h"
#include "bus/sts_bus.h"
#include "control/rate_loop.h"
#include "core/args.h"

using namespace johnny;

int main(int argc, char** argv) {
  try {
    Args a(argc, argv, {"mock", "scan", "no-write", "no-sync-read", "slow", "no-regs", "help"});
    if (a.has("help")) {
      std::puts("johnny-bus-bench [--mock | --port /dev/ttyACM0] [--baud 1000000] [--ids 1-18] [--exclude 12]\n"
                "                 [--cycles 500] [--chunk 9] [--hz 0 (0 = back to back)] [--scan] [--slow]\n"
                "                 [--no-write] [--no-sync-read] [--no-regs]");
      return 0;
    }
    std::set<int> idset = parse_id_list(a.str("ids", "1-18"));
    for (int x : parse_id_list(a.str("exclude", ""))) idset.erase(x);
    std::vector<std::uint8_t> ids(idset.begin(), idset.end());

    std::unique_ptr<SerialPort> port;
    if (a.has("mock")) {
      std::set<std::uint8_t> s(ids.begin(), ids.end());
      port = std::make_unique<sts::MockStsPort>(s);
    } else {
      port = open_posix_serial(a.str("port", "/dev/ttyACM0"), static_cast<int>(a.num("baud", 1'000'000)));
    }
    sts::BusOptions bo;
    bo.sync_read_chunk = static_cast<int>(a.num("chunk", bo.sync_read_chunk));
    bo.use_sync_read = !a.has("no-sync-read");
    sts::StsBus bus(*port, bo);

    if (a.has("scan")) {
      Nanos t = now_ns();
      auto found = bus.scan(0, 30);
      std::printf("scan 0..30 (%.0f ms):", ns_to_us(now_ns() - t) / 1e3);
      for (auto id : found) std::printf(" %d", id);
      std::printf("\n");
    }

    if (!a.has("no-regs")) {
      std::printf("id  fw    ret_delay  P  D  I  acc  goal_speed  torque\n");
      for (auto id : ids) {
        try {
          std::printf("%2d  %d.%-3d %9d %2d %2d %2d %4d %11d %7d\n", id, bus.read_reg(id, 0), bus.read_reg(id, 1),
                      bus.read_reg(id, sts::kRegReturnDelay), bus.read_reg(id, sts::kRegP), bus.read_reg(id, sts::kRegD),
                      bus.read_reg(id, sts::kRegI), bus.read_reg(id, sts::kRegAcceleration),
                      bus.read_reg(id, sts::kRegGoalSpeed), bus.read_reg(id, sts::kRegTorqueEnable));
        } catch (const std::exception& e) {
          std::printf("%2d  -- %s\n", id, e.what());
        }
      }
    }

    const int cycles = static_cast<int>(a.num("cycles", 500));
    const double hz = a.num("hz", 0);
    const bool write = !a.has("no-write"), slow = a.has("slow");
    std::vector<std::uint8_t> buf(ids.size() * 16), wbuf(ids.size() * 2), slow_ids;
    std::unique_ptr<bool[]> ok(new bool[ids.size()]);
    LatencyHist h_read, h_write, h_slow, h_total;
    std::uint64_t incomplete = 0, missing = 0;
    std::size_t cursor = 0;
    RateLoop loop(hz > 0 ? hz : 1000.0);

    for (int c = 0; c < cycles; ++c) {
      if (hz > 0) loop.wait();
      Nanos t0 = now_ns();
      int got = bus.sync_read(ids, sts::kRegPresentPosition, 4, buf, std::span(ok.get(), ids.size()));
      Nanos t1 = now_ns();
      if (got != static_cast<int>(ids.size())) {
        ++incomplete;
        missing += ids.size() - static_cast<std::size_t>(got);
      }
      if (write) {
        std::vector<std::uint8_t> wid;
        std::size_t k = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
          if (!ok[i]) continue;
          wbuf[2 * k] = buf[i * 4];
          wbuf[2 * k + 1] = buf[i * 4 + 1];
          wid.push_back(ids[i]);
          ++k;
        }
        bus.sync_write(sts::kRegGoalPosition, 2, wid, std::span(wbuf.data(), 2 * k));
      }
      Nanos t2 = now_ns();
      if (slow) {
        slow_ids.clear();
        for (int s = 0; s < 3; ++s) slow_ids.push_back(ids[cursor++ % ids.size()]);
        bus.sync_read(slow_ids, sts::kRegPresentLoad, 11, buf, std::span(ok.get(), slow_ids.size()));
      }
      Nanos t3 = now_ns();
      h_read.record(t1 - t0);
      h_write.record(t2 - t1);
      h_slow.record(t3 - t2);
      h_total.record(t3 - t0);
    }
    std::printf("\n%zu servos, %d cycles, chunk %d, %s, %s\n", ids.size(), cycles, bo.sync_read_chunk,
                bo.use_sync_read ? "SYNC_READ" : "per-servo READ", a.has("mock") ? "MOCK bus" : "real bus");
    std::printf("  sync read pos+speed : %s\n", h_read.summary().c_str());
    if (write) std::printf("  sync write goal     : %s\n", h_write.summary().c_str());
    if (slow) std::printf("  slow read (3 servos): %s\n", h_slow.summary().c_str());
    std::printf("  full cycle          : %s\n", h_total.summary().c_str());
    std::printf("  incomplete reads    : %llu (%llu missing replies)\n", static_cast<unsigned long long>(incomplete),
                static_cast<unsigned long long>(missing));
    std::printf("  budget at 50 Hz     : %.1f %% of 20 ms (p99)\n", h_total.percentile_us(0.99) / 200.0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "johnny-bus-bench: %s\n", e.what());
    return 1;
  }
}
