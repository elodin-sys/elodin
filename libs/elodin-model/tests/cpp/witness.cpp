// elodin_witness.hpp writing one room's temperature for three ticks: the same root with and
// without the raw bytes, and a tick that misses a record refused.
#include "elodin_witness.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

void expect(bool condition, const char* what)
{
    if (!condition)
        throw std::runtime_error(std::string("expected ") + what);
}

// `call` must throw a message that contains `text`.
void expect_throw(const std::function<void()>& call, const char* text)
{
    try {
        call();
    } catch (const std::exception& error) {
        if (std::string(error.what()).find(text) == std::string::npos)
            throw std::runtime_error(std::string("expected an error about ") + text + ", got: " + error.what());
        return;
    }
    throw std::runtime_error(std::string("expected an error about ") + text);
}

const std::string SCHEMA = R"({
  "entities": [[1, "room_0"]],
  "batches": [{
    "name": "rooms",
    "fields": [{
      "name": "temp", "component": "temp", "dtype": "float64", "shape": [1], "row_bytes": 8,
      "access": "write", "entities": [1]
    }]
  }],
  "channels": [],
  "stages": ["after_systems"],
  "records": [{"stage": 0, "kind": "field", "name": "rooms.temp", "batch": 0, "index": 0, "row_bytes": 8}]
})";
const std::string LABELS = R"({"build":"witness","start_timestamp":0,"hooks":[]})";

} // namespace

int main()
{
    try {
        std::string raw_root, digest_root;
        {
            elodin::WitnessWriter raw("witness_raw.bin", SCHEMA, LABELS, true);
            elodin::WitnessWriter digests("witness_digests.bin", SCHEMA, LABELS, false);
            expect(raw.stages().size() == 1 && raw.stage_index("after_systems") == 0, "one stage");
            expect(raw.records().size() == 1 && raw.records()[0].name == "rooms.temp"
                    && raw.records()[0].kind == ELODIN_WITNESS_KIND_FIELD && raw.records()[0].hashed,
                "the schema's one hashed field");
            for (std::uint64_t tick = 0; tick < 3; ++tick) {
                const double temperature = 20.0 + static_cast<double>(tick);
                const auto timestamp = static_cast<std::int64_t>(tick) * 1000;
                for (elodin::WitnessWriter* witness : { &raw, &digests }) {
                    witness->begin(tick, timestamp);
                    witness->add(&temperature, sizeof temperature);
                    witness->end();
                }
            }
            expect(raw.ticks() == 3 && digests.ticks() == 3, "three ticks");
            digests.begin(3, 3000);
            expect_throw([&] { digests.end(); }, "expected 1");
            expect(digests.ticks() == 3, "the refused tick left out");
            raw_root = raw.finish();
            digest_root = digests.finish();
        }
        std::remove("witness_raw.bin");
        std::remove("witness_digests.bin");
        expect(raw_root.size() == 64 && raw_root == digest_root, "one root with and without raw bytes");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    std::puts("the witness writer records the same root with and without raw bytes");
    return 0;
}
