#include "elodin_witness.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void require(bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

int main()
{
    const std::string schema_json = R"({
      "entities": [[1, "room_0"]],
      "batches": [{
        "name": "rooms",
        "fields": [{
          "name": "temp",
          "component": "temp",
          "dtype": "float64",
          "shape": [1],
          "row_bytes": 8,
          "access": "write",
          "entities": [1]
        }]
      }],
      "channels": [],
      "stages": ["after_systems"],
      "records": [{
        "stage": 0,
        "kind": "field",
        "name": "rooms.temp",
        "batch": 0,
        "index": 0,
        "row_bytes": 8
      }]
    })";
    const std::string labels_json = R"({"build":"witness_test","start_timestamp":0,"hooks":[]})";

    const std::string path_a = "witness_a.bin";
    const std::string path_b = "witness_b.bin";

    std::string root_a;
    std::string root_b;
    {
        elodin::WitnessWriter a(path_a, schema_json, labels_json, true);
        elodin::WitnessWriter b(path_b, schema_json, labels_json, false);
        require(a.stages().size() == 1 && a.stage_index("after_systems") == 0, "stage lookup");
        require(a.records().size() == 1 && a.records()[0].name == "rooms.temp" && a.records()[0].hashed,
                "record metadata");
        for (std::uint64_t tick = 0; tick < 3; ++tick) {
            const double value = 20.0 + static_cast<double>(tick);
            const std::int64_t ts = static_cast<std::int64_t>(tick) * 1000;
            a.begin(tick, ts);
            a.add(&value, sizeof value);
            a.end();
            b.begin(tick, ts);
            b.add(&value, sizeof value);
            b.end();
        }
        require(a.ticks() == 3 && b.ticks() == 3, "tick count");
        root_a = a.finish();
        root_b = b.finish();
    }
    require(root_a.size() == 64 && root_a == root_b, "identical deterministic root");
    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
    return 0;
}
