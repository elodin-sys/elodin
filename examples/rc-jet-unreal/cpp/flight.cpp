#include "flight.h"
#include "elodin_model.h"
#include "elodin_step_hook.h"
#include "elodin_witness.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error;

void check(int code)
{
    if (code)
        throw std::runtime_error(elodin_model_error());
}
template <typename T> T* require(T* ptr)
{
    if (!ptr)
        throw std::runtime_error(elodin_model_error());
    return ptr;
}

// Only one entity is in the flight interface. The exported schema owns column order.
struct Field {
    ElodinModelInterfaceField field {};
    std::vector<double> data;
};
} // namespace

struct RcJetFlight {
    ElodinModelProgram* program = nullptr;
    ElodinModelInstance* instance = nullptr;
    ElodinHook* hook = nullptr;
    ElodinWitness* witness = nullptr;
    std::vector<ElodinWitnessRecord> records;
    size_t flight = 0;
    uint64_t tick = 0;
    int64_t step_ns = 0;
    std::vector<Field> fields;
    std::vector<ElodinColumn> columns;
    RcJetFrame snapshot {};
    struct Copy {
        double* out;
        size_t index;
    };
    std::vector<Copy> copies;

    ~RcJetFlight()
    {
        elodin_hook_close(hook);
        elodin_witness_close(witness);
        elodin_model_destroy(instance);
        elodin_model_close(program);
    }
    void bind(const char* name, double* dest, size_t bytes)
    {
        for (size_t i = 0; i < fields.size(); ++i) {
            const auto& f = fields[i].field;
            if (!std::strcmp(name, f.name) && f.row_bytes == bytes) {
                copies.push_back({ dest, i });
                return;
            }
        }
        throw std::runtime_error(std::string("Incompatible rc-jet field: ") + name);
    }
    void open(const char* runtime, const char* schema, const char* output)
    {
        if (!runtime || !*runtime)
            throw std::runtime_error("RC_JET_RUNTIME is missing");
        const std::string root(runtime);
        if (setenv("RC_JET_RUNTIME", root.c_str(), 1))
            throw std::runtime_error("Cannot select runtime");
        program = require(elodin_model_open());
        instance = require(elodin_model_create(program));
        check(elodin_model_nominal_time_step(program, &snapshot.dt));
        step_ns = std::llround(snapshot.dt * 1e9);
        auto iface = elodin_model_interface_index(program, "flight");
        if (iface < 0 || elodin_model_interface_rows(program, iface) != 1 || step_ns != 3333333)
            throw std::runtime_error("Expected one aircraft at 300 Hz");
        flight = static_cast<size_t>(iface);
        fields.resize(elodin_model_interface_field_count(program, flight));
        for (size_t i = 0; i < fields.size(); ++i) {
            auto& slot = fields[i];
            auto& f = slot.field;
            f.struct_size = sizeof f;
            check(elodin_model_interface_field(program, flight, i, &f));
            ElodinModelComponentType t {};
            t.struct_size = sizeof t;
            check(elodin_model_component_type(program, f.component, &t));
            if (std::strcmp(t.dtype, "float64") || f.row_bytes % sizeof(double))
                throw std::runtime_error("The flight hook expects float64 columns");
            slot.data.resize(f.row_bytes / sizeof(double));
            columns.push_back(
                { f.name, reinterpret_cast<uint8_t*>(slot.data.data()), f.row_bytes, f.writable });
        }
#define BIND(key) bind(#key, reinterpret_cast<double*>(&snapshot.key), sizeof snapshot.key)
        BIND(world_pos);
        BIND(world_vel);
        BIND(site);
        BIND(airspeed);
        BIND(spool_speed);
        BIND(aero_valid);
        BIND(pilot);
        BIND(command);
        BIND(control_surfaces);
        BIND(status);
        BIND(flight_mode);
#undef BIND
#ifdef __APPLE__
        const auto lib = root + "/lib/librc_jet_hook.dylib";
#else
        const auto lib = root + "/lib/librc_jet_hook.so";
#endif
        hook = require(elodin_hook_open(lib.c_str(), "rc_jet_step"));
        if (schema || output) {
            if (!schema || !output)
                throw std::runtime_error("Missing trace file or schema");
            std::ifstream in(schema);
            if (!in)
                throw std::runtime_error("Cannot open reference schema");
            std::string spec { std::istreambuf_iterator<char>(in), {} };
            witness = require(elodin_witness_open(output, spec.data(), spec.size(), nullptr, 0, 1));
            if (elodin_witness_stage_count(witness) != 2
                || std::strcmp(elodin_witness_stage_name(witness, 0), "after_systems")
                || std::strcmp(elodin_witness_stage_name(witness, 1), "after_hook:0"))
                throw std::runtime_error("Unexpected witness stages");
            records.resize(elodin_witness_record_count(witness));
            for (size_t i = 0; i < records.size(); ++i) {
                auto& r = records[i];
                r.struct_size = sizeof r;
                check(elodin_witness_record_info(witness, i, &r));
                if (r.kind == ELODIN_WITNESS_KIND_DEFERRED)
                    continue;
                if (r.kind != ELODIN_WITNESS_KIND_FIELD || r.batch != 0 || r.index >= columns.size()
                    || r.row_bytes != columns[r.index].row_bytes)
                    throw std::runtime_error("Unexpected flight witness schema");
            }
        }
    }
    void record(size_t stage)
    {
        for (auto& r : records)
            if (r.stage != stage)
                continue;
            else if (r.kind == ELODIN_WITNESS_KIND_DEFERRED)
                check(elodin_witness_add_record(witness, nullptr, 0));
            else
                check(elodin_witness_add_record(witness, columns[r.index].data, r.row_bytes));
    }
    void step()
    {
        const auto us = static_cast<int64_t>(tick) * step_ns / 1000;
        check(elodin_model_step(instance));
        for (size_t i = 0; i < columns.size(); ++i) {
            const auto& c = columns[i];
            check(elodin_model_interface_read(instance, flight, i, c.data, c.row_bytes));
        }
        if (witness) {
            check(elodin_witness_begin_tick(witness, tick, us));
            record(0);
        }
        if (!tick)
            check(elodin_hook_initialize(hook, 1, tick, us, columns.data(), columns.size()));
        check(elodin_hook_call(hook, tick, us, columns.data(), columns.size()));
        for (size_t i = 0; i < columns.size(); ++i) {
            const auto& c = columns[i];
            if (c.writable)
                check(elodin_model_interface_write(instance, flight, i, c.data, c.row_bytes));
        }
        if (witness) {
            record(1);
            check(elodin_witness_end_tick(witness));
        }
        for (auto& c : copies) {
            const auto& src = fields[c.index];
            std::memcpy(c.out, src.data.data(), src.field.row_bytes);
        }
        snapshot.tick = tick++;
    }
};

RcJetFlight* rcjet_open(const char* runtime, const char* schema, const char* witness)
{
    try {
        error.clear();
        auto s = std::make_unique<RcJetFlight>();
        s->open(runtime, schema, witness);
        return s.release();
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}
bool rcjet_step(RcJetFlight* s, RcJetFrame* out)
{
    try {
        s->step();
        *out = s->snapshot;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}
bool rcjet_close(RcJetFlight* s)
{
    std::unique_ptr<RcJetFlight> owner(s);
    if (s && s->witness
        && elodin_witness_finish(s->witness, error.empty() ? nullptr : error.c_str(), nullptr, 0)) {
        if (error.empty())
            error = elodin_model_error();
        return false;
    }
    return true;
}
const char* rcjet_error() { return error.c_str(); }
