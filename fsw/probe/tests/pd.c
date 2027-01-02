#include "test.h"
#include "../pd.h"

// A source on the other end of the CC line
typedef struct {
    Pd pd;
    U32 now;
    U8 id;
    U8 revision;
    U8 sent[PdMessageMax];  // the sink's last message that is no GoodCRC
    U32 sent_count;
} Bench;

enum { Fixed5 = (100u << 10) | 300u, Fixed9 = (180u << 10) | 300u, Fixed20 = (400u << 10) | 325u, Fixed28 = (560u << 10) | 500u };
#define Pps 0xC0DC213Cu

static U8 type_of(Bench const *bench) { return bench->sent[0] & 0x1Fu; }

static void acknowledge(Bench *bench) {
    U8 message[2];
    write_le16(message, (U16)(PdControl_GoodCrc | (read_le16(bench->sent) & (7u << 9))));
    pd_receive(&bench->pd, message, 2u, bench->now);
}

// Runs the sink for ms, answering its messages with GoodCRC if asked to
static void run(Bench *bench, U32 ms, bool answer) {
    for (U32 end = bench->now + ms; bench->now != end; bench->now++) {
        pd_cc(&bench->pd, 0u, 3u, bench->now);
        U8 message[PdMessageMax];
        U32 size = pd_transmit(&bench->pd, message, bench->now);
        if (size == 0u || (message[0] & 0x1Fu) == PdControl_GoodCrc) continue;
        memcpy(bench->sent, message, size);
        bench->sent_count++;
        if (answer) acknowledge(bench);
    }
}

// Sends a message, and checks that GoodCRC with its ID is the first thing to come back
static void source_sends(Bench *bench, U8 type, U32 const *objects, U32 count) {
    U8 message[PdMessageMax];
    write_le16(message, (U16)(type | (bench->revision << 6) | (1u << 8) | (bench->id << 9) | (count << 12)));
    for (U32 i = 0u; i < count; i++) write_le32(message + 2u + 4u * i, objects[i]);
    pd_receive(&bench->pd, message, 2u + 4u * count, bench->now);
    U8 reply[PdMessageMax];
    CHECK(pd_transmit(&bench->pd, reply, bench->now) == 2u);
    CHECK((reply[0] & 0x1Fu) == PdControl_GoodCrc);
    CHECK(((reply[1] >> 1) & 7u) == bench->id);
    bench->id = (bench->id + 1u) & 7u;
}

static Bench attached(void) {
    Bench bench = {.now = 0xFFFFFF00u, .revision = 2u};  // the clock wraps during the tests
    run(&bench, PdAttachMs + 2u, true);
    CHECK(bench.pd.state == PdState_WaitCaps && bench.pd.on_cc2);
    return bench;
}

static Bench contracted(void) {
    Bench bench = attached();
    U32 const caps[] = {Fixed5, Fixed9, Fixed20, Fixed28, Pps};
    source_sends(&bench, PdData_SourceCaps, caps, 5u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdData_Request);
    source_sends(&bench, PdControl_Accept, 0, 0u);
    run(&bench, 200u, true);
    CHECK(bench.pd.contract_mv == 0u);
    source_sends(&bench, PdControl_PsRdy, 0, 0u);
    CHECK(bench.pd.state == PdState_Contract);
    return bench;
}

static void test_contract(void) {
    Bench bench = contracted();
    // Object 3, USB capable, no suspend, 3.25 A twice
    CHECK(read_le32(bench.sent + 2) == ((3u << 28) | (1u << 25) | (1u << 24) | (325u << 10) | 325u));
    CHECK(bench.pd.contract_mv == 20000u && bench.pd.contract_ma == 3250u);
    U32 count = bench.sent_count;
    run(&bench, 5000u, true);
    CHECK(bench.sent_count == count);  // silent once settled
}

static void test_five_volt_host(void) {
    Bench bench = attached();
    U32 const caps[] = {Fixed5};
    source_sends(&bench, PdData_SourceCaps, caps, 1u);
    run(&bench, 2u, true);
    source_sends(&bench, PdControl_Accept, 0, 0u);
    source_sends(&bench, PdControl_PsRdy, 0, 0u);
    CHECK(bench.pd.contract_mv == 5000u && bench.pd.contract_ma == 3000u);
}

static void test_source_without_pd(void) {
    Bench bench = attached();
    run(&bench, 5000u, false);
    CHECK(type_of(&bench) == PdControl_SoftReset);
    CHECK(bench.pd.state == PdState_NoContract && bench.pd.contract_mv == 0u);
    U32 count = bench.sent_count;
    CHECK(count == PdSendCount * PdSoftResetCount);
    run(&bench, 5000u, false);
    CHECK(bench.sent_count == count);
    // It still answers a source that speaks up late
    U32 const caps[] = {Fixed5, Fixed9};
    source_sends(&bench, PdData_SourceCaps, caps, 2u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdData_Request);
}

// The probe restarted while the source kept its contract
static void test_soft_reset_recovers_an_old_contract(void) {
    Bench bench = attached();
    bench.id = 5u;
    run(&bench, PdSourceCapsMs + 2u, true);
    CHECK(type_of(&bench) == PdControl_SoftReset);
    bench.id = 0u;
    source_sends(&bench, PdControl_Accept, 0, 0u);
    U32 const caps[] = {Fixed5, Fixed20};
    source_sends(&bench, PdData_SourceCaps, caps, 2u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdData_Request && ((bench.sent[1] >> 1) & 7u) == 1u);
}

static void test_resends_with_the_same_id(void) {
    Bench bench = attached();
    U32 const caps[] = {Fixed5};
    source_sends(&bench, PdData_SourceCaps, caps, 1u);
    run(&bench, PdAcknowledgeMs + 1u, false);
    CHECK(bench.sent_count == 2u && ((bench.sent[1] >> 1) & 7u) == 0u);
    // Accept without the GoodCRC before it: the next message has the next ID
    source_sends(&bench, PdControl_Accept, 0, 0u);
    source_sends(&bench, PdControl_PsRdy, 0, 0u);
    run(&bench, 20u, true);
    CHECK(bench.sent_count == 2u);
    source_sends(&bench, PdControl_GetSinkCap, 0, 0u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdData_SinkCaps && ((bench.sent[1] >> 1) & 7u) == 1u);
}

static void test_repeated_message_is_handled_once(void) {
    Bench bench = contracted();
    U32 count = bench.sent_count;
    source_sends(&bench, PdControl_GetSinkCap, 0, 0u);
    run(&bench, 2u, true);
    bench.id--;
    source_sends(&bench, PdControl_GetSinkCap, 0, 0u);  // our GoodCRC got lost
    run(&bench, 20u, true);
    CHECK(bench.sent_count == count + 1u);
}

static void test_refuses_what_it_cannot_do(void) {
    Bench bench = contracted();
    source_sends(&bench, 10u, 0, 0u);  // PR_Swap
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdControl_NotSupported);
    U32 const discover_identity[] = {0xFF00A001u};
    source_sends(&bench, PdData_Vendor, discover_identity, 1u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdControl_NotSupported && bench.pd.state == PdState_Contract);

    bench = attached();
    bench.revision = 1u;
    U32 const caps[] = {Fixed5};
    source_sends(&bench, PdData_SourceCaps, caps, 1u);
    run(&bench, 2u, true);
    CHECK((bench.sent[0] >> 6) == 1u);  // PD 2.0 from now on
    source_sends(&bench, PdControl_Accept, 0, 0u);
    source_sends(&bench, PdControl_PsRdy, 0, 0u);
    U32 count = bench.sent_count;
    source_sends(&bench, PdData_Vendor, discover_identity, 1u);
    run(&bench, 20u, true);
    CHECK(bench.sent_count == count);
    source_sends(&bench, 10u, 0, 0u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdControl_Reject);
}

static void test_wait_and_reject(void) {
    Bench bench = attached();
    U32 const caps[] = {Fixed5, Fixed9};
    source_sends(&bench, PdData_SourceCaps, caps, 2u);
    run(&bench, 2u, true);
    source_sends(&bench, PdControl_Wait, 0, 0u);
    run(&bench, PdAskAgainMs - 10u, true);
    CHECK(bench.sent_count == 1u);
    run(&bench, 20u, true);
    CHECK(bench.sent_count == 2u && type_of(&bench) == PdData_Request);
    source_sends(&bench, PdControl_Reject, 0, 0u);
    CHECK(bench.pd.state == PdState_NoContract);
}

static void test_source_resets(void) {
    Bench bench = contracted();
    bench.id = 0u;
    source_sends(&bench, PdControl_SoftReset, 0, 0u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdControl_Accept && ((bench.sent[1] >> 1) & 7u) == 0u);
    CHECK(bench.pd.state == PdState_WaitCaps);

    bench = contracted();
    pd_hard_reset(&bench.pd, bench.now);
    CHECK(bench.pd.contract_mv == 0u);
    U32 count = bench.sent_count;
    run(&bench, 1500u, true);  // VBUS off and on again
    CHECK(bench.sent_count == count);
    bench.id = 0u;
    U32 const caps[] = {Fixed5, Fixed20};
    source_sends(&bench, PdData_SourceCaps, caps, 2u);
    run(&bench, 2u, true);
    CHECK(type_of(&bench) == PdData_Request);
}

static void test_cable(void) {
    Bench bench = contracted();
    for (U32 i = 0u; i < 1000u; i++) pd_cc(&bench.pd, 0u, i % 8u == 0u ? 3u : 0u, bench.now++);  // messages
    CHECK(bench.pd.state == PdState_Contract);
    for (U32 i = 0u; i < PdDetachMs + 2u; i++) pd_cc(&bench.pd, 0u, 0u, bench.now++);
    CHECK(bench.pd.state == PdState_Detached && bench.pd.contract_mv == 0u);
    for (U32 i = 0u; i < 1000u; i++) pd_cc(&bench.pd, 1u, 1u, bench.now++);  // no cable pulls up both
    CHECK(bench.pd.state == PdState_Detached);
    for (U32 i = 0u; i < PdAttachMs + 2u; i++) pd_cc(&bench.pd, 1u, 0u, bench.now++);
    CHECK(bench.pd.state == PdState_WaitCaps && !bench.pd.on_cc2);
}

static void test_damaged_messages(void) {
    Bench bench = contracted();
    U32 random = 1u;
    for (U32 i = 0u; i < 200000u; i++) {
        U8 message[PdMessageMax];
        for (U32 byte = 0u; byte < sizeof(message); byte++) {
            random = random * 1664525u + 1013904223u;
            message[byte] = (U8)(random >> 24);
        }
        pd_receive(&bench.pd, message, (random >> 8) % (PdMessageMax + 1u), bench.now);
        U8 reply[PdMessageMax];
        CHECK(pd_transmit(&bench.pd, reply, bench.now) <= PdMessageMax);
        CHECK(bench.pd.requested_mv <= PdMaxMv);
        bench.now += random >> 30;
    }
}

int main(void) {
    test_contract();
    test_five_volt_host();
    test_source_without_pd();
    test_soft_reset_recovers_an_old_contract();
    test_resends_with_the_same_id();
    test_repeated_message_is_handled_once();
    test_refuses_what_it_cannot_do();
    test_wait_and_reject();
    test_source_resets();
    test_cable();
    test_damaged_messages();
    puts("PASS pd: contract, retries, resets, cable, damaged messages");
    return 0;
}
