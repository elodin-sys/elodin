// C++17 wrapper over elodin_witness.h, which writes Elodin's deterministic witness.
//
//     auto witness = elodin::WitnessWriter::from_schema_file("run.witness", "witness-schema.json");
//     witness.begin(tick, timestamp);
//     witness.add(position.data(), position.size() * sizeof(double));   // one per records()
//     witness.end();
//     const std::string root = witness.finish();
//
// A failure throws std::runtime_error with the library's message. Use a writer from one thread
// at a time; code built without exceptions uses elodin_witness.h.
#ifndef ELODIN_WITNESS_HPP
#define ELODIN_WITNESS_HPP

#include "elodin_model.hpp"
#include "elodin_witness.h"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace elodin {

struct WitnessRecord {
    std::size_t stage {};
    std::uint32_t kind {};
    std::string name;
    std::int64_t batch { -1 };
    std::size_t index {};
    std::size_t row_bytes {};
    bool hashed {};
};

class WitnessWriter {
public:
    WitnessWriter(const std::string& path,
                  const std::string& schema_json,
                  const std::string& labels_json = {},
                  bool raw = false)
        : handle_(
              elodin_witness_open(path.c_str(),
                                  schema_json.data(),
                                  schema_json.size(),
                                  labels_json.empty() ? nullptr : labels_json.data(),
                                  labels_json.size(),
                                  raw ? 1u : 0u),
              elodin_witness_close)
    {
        if (!handle_)
            throw std::runtime_error(std::string("open witness: ") + elodin_model_error());
        const std::size_t stage_count = elodin_witness_stage_count(handle_.get());
        stages_.reserve(stage_count);
        for (std::size_t i = 0; i < stage_count; ++i)
            stages_.emplace_back(elodin_witness_stage_name(handle_.get(), i));
        const std::size_t record_count = elodin_witness_record_count(handle_.get());
        records_.reserve(record_count);
        for (std::size_t i = 0; i < record_count; ++i) {
            ElodinWitnessRecord raw_record {};
            raw_record.struct_size = sizeof raw_record;
            check(elodin_witness_record_info(handle_.get(), i, &raw_record), "witness record");
            records_.push_back({
                raw_record.stage,
                raw_record.kind,
                raw_record.name,
                raw_record.batch,
                raw_record.index,
                raw_record.row_bytes,
                raw_record.hashed != 0,
            });
        }
    }

    static WitnessWriter from_schema_file(const std::string& path,
                                          const std::string& schema_path,
                                          const std::string& labels_json = {},
                                          bool raw = false)
    {
        std::ifstream stream(schema_path);
        if (!stream)
            throw std::runtime_error("cannot open witness schema " + schema_path);
        const std::string schema_json((std::istreambuf_iterator<char>(stream)),
                                      std::istreambuf_iterator<char>());
        return WitnessWriter(path, schema_json, labels_json, raw);
    }

    const std::vector<std::string>& stages() const { return stages_; }
    const std::vector<WitnessRecord>& records() const { return records_; }

    std::size_t stage_index(const std::string& name) const
    {
        for (std::size_t i = 0; i < stages_.size(); ++i)
            if (stages_[i] == name)
                return i;
        throw std::runtime_error("witness schema has no stage " + name);
    }

    void begin(std::uint64_t tick, std::int64_t timestamp)
    {
        check(elodin_witness_begin_tick(handle_.get(), tick, timestamp), "begin witness tick");
    }

    void add(const void* bytes, std::size_t size)
    {
        check(elodin_witness_add_record(handle_.get(), bytes, size), "add witness record");
    }

    void end()
    {
        check(elodin_witness_end_tick(handle_.get()), "end witness tick");
    }

    std::string finish(const char* failure = nullptr)
    {
        char root[65] {};
        check(elodin_witness_finish(handle_.get(), failure, root, sizeof root), "finish witness");
        return std::string(root);
    }

    std::uint64_t ticks() const { return elodin_witness_ticks(handle_.get()); }

private:
    std::unique_ptr<ElodinWitness, decltype(&elodin_witness_close)> handle_;
    std::vector<std::string> stages_;
    std::vector<WitnessRecord> records_;
};

} // namespace elodin

#endif
