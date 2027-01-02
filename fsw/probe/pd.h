#ifndef PD_H
#define PD_H

#include "core.h"

// USB Power Delivery sink: asks for the highest fixed voltage up to 20 V.
// Protocol only, no hardware access, so the host tests run it as is.
//
// It never sends a Hard Reset, where the specification asks for one: that cuts
// VBUS, and with it the power of a running stack. A Soft Reset renegotiates
// without that, and a source that ignores it stays at 5 V.

enum {
    PdMaxMv = 20000,
    PdMessageMax = 30,        // header and 7 data objects

    PdAttachMs = 20,
    PdDetachMs = 50,          // messages pull the CC line low for a while
    PdAcknowledgeMs = 4,      // longest message and its GoodCRC
    PdSendCount = 3,
    PdReplyMs = 30,           // tSenderResponse
    PdSourceCapsMs = 620,     // tTypeCSinkWaitCap
    PdTransitionMs = 550,     // tPSTransition
    PdAskAgainMs = 100,       // tSinkRequest
    PdSoftResetCount = 3,
};

typedef enum {
    PdState_Detached = 0,
    PdState_WaitCaps,
    PdState_WaitAccept,
    PdState_WaitPower,
    PdState_AskAgain,
    PdState_SoftReset,
    PdState_Contract,
    PdState_NoContract,       // 5 V; still answers if the source speaks up
} PdState;

typedef enum {
    PdControl_GoodCrc = 1,
    PdControl_GotoMin = 2,
    PdControl_Accept = 3,
    PdControl_Reject = 4,
    PdControl_Ping = 5,
    PdControl_PsRdy = 6,
    PdControl_GetSinkCap = 8,
    PdControl_Wait = 12,
    PdControl_SoftReset = 13,
    PdControl_NotSupported = 16,
} PdControl;

typedef enum {
    PdData_SourceCaps = 1,
    PdData_Request = 2,
    PdData_SinkCaps = 4,
    PdData_Vendor = 15,
} PdData;

typedef struct {
    PdState state;
    U32 deadline_ms;
    bool on_cc2;
    U32 cc_changed_ms;        // last time CC disagreed with the state

    U8 revision;              // header field: 1 is PD 2.0, 2 is PD 3.x
    U8 received_id;           // 0xFF: none yet
    U8 send_id;
    U8 soft_resets;

    U16 acknowledge;          // GoodCRC header to send, or 0
    U8 message[PdMessageMax]; // ours, until the source acknowledges it
    U8 message_size;
    U8 sends_left;
    bool sent;
    U32 sent_ms;

    U32 request;
    U16 requested_mv;
    U16 requested_ma;
    U16 contract_mv;          // 0: no contract
    U16 contract_ma;
} Pd;

static bool pd__reached(U32 now_ms, U32 deadline_ms) {
    return (S32)(now_ms - deadline_ms) >= 0;
}

static void pd__enter(Pd *pd, PdState state, U32 deadline_ms) {
    pd->state = state;
    pd->deadline_ms = deadline_ms;
}

static void pd__settle(Pd *pd) {
    pd__enter(pd, pd->contract_mv ? PdState_Contract : PdState_NoContract, 0u);
}

static void pd__send(Pd *pd, U8 type, U32 const *objects, U32 count) {
    write_le16(pd->message, (U16)(type | (pd->revision << 6) | (pd->send_id << 9) | (count << 12)));
    for (U32 i = 0u; i < count; i++) write_le32(pd->message + 2u + 4u * i, objects[i]);
    pd->message_size = (U8)(2u + 4u * count);
    pd->sends_left = PdSendCount;
    pd->sent = false;
}

static void pd__acknowledged(Pd *pd) {
    pd->message_size = 0u;
    pd->send_id = (pd->send_id + 1u) & 7u;
}

static void pd__restart(Pd *pd) {
    pd->message_size = 0u;
    pd->send_id = 0u;
    pd->received_id = 0xFFu;
}

static void pd__soft_reset(Pd *pd, U32 now_ms) {
    pd__restart(pd);
    if (pd->soft_resets >= PdSoftResetCount) {
        pd__settle(pd);
        return;
    }
    pd->soft_resets++;
    pd__send(pd, PdControl_SoftReset, 0, 0u);
    pd__enter(pd, PdState_SoftReset, now_ms + PdReplyMs);
}

static void pd__request(Pd *pd, U32 now_ms) {
    pd__send(pd, PdData_Request, &pd->request, 1u);
    pd__enter(pd, PdState_WaitAccept, now_ms + PdReplyMs);
}

static void pd__source_caps(Pd *pd, U8 const *objects, U32 count, U32 now_ms) {
    U32 best = 0u;
    pd->requested_mv = 0u;
    for (U32 i = 0u; i < count; i++) {
        U32 object = read_le32(objects + 4u * i);
        U32 mv = ((object >> 10) & 0x3FFu) * 50u;
        if ((object >> 30) != 0u || mv > PdMaxMv || mv <= pd->requested_mv) continue;
        best = i + 1u;
        pd->requested_mv = (U16)mv;
        pd->requested_ma = (U16)((object & 0x3FFu) * 10u);
    }
    if (best == 0u) return;
    U32 current = udiv32(pd->requested_ma, 10u);
    // Hosts such as Macs drop USB data unless bit 25, USB Communications Capable, is set.
    pd->request = (best << 28) | (1u << 25) | (1u << 24) | (current << 10) | current;
    pd__request(pd, now_ms);
}

static void pd__sink_caps(Pd *pd) {
    static U16 const volts[] = {5u, 9u, 15u, 20u};
    U32 objects[ArrayCount(volts)];
    for (U32 i = 0u; i < ArrayCount(volts); i++) objects[i] = ((volts[i] * 20u) << 10) | 300u;  // 3 A
    objects[0] |= (1u << 28) | (1u << 26);  // wants more than 5 V, USB capable
    pd__send(pd, PdData_SinkCaps, objects, ArrayCount(volts));
}

static void pd__refuse(Pd *pd) {
    pd__send(pd, pd->revision >= 2u ? PdControl_NotSupported : PdControl_Reject, 0, 0u);
}

static void pd__control(Pd *pd, U8 type, U32 now_ms) {
    switch (type) {
    case PdControl_Accept:
        if (pd->state == PdState_WaitAccept) pd__enter(pd, PdState_WaitPower, now_ms + PdTransitionMs);
        if (pd->state == PdState_SoftReset) pd__enter(pd, PdState_WaitCaps, now_ms + PdSourceCapsMs);
        return;
    case PdControl_Reject:
        if (pd->state == PdState_WaitAccept) pd__settle(pd);
        return;
    case PdControl_Wait:
        if (pd->state == PdState_WaitAccept) pd__enter(pd, PdState_AskAgain, now_ms + PdAskAgainMs);
        return;
    case PdControl_PsRdy:
        if (pd->state != PdState_WaitPower) return;
        pd->contract_mv = pd->requested_mv;
        pd->contract_ma = pd->requested_ma;
        pd->soft_resets = 0u;
        pd__settle(pd);
        return;
    case PdControl_GetSinkCap:
        pd__sink_caps(pd);
        return;
    case PdControl_SoftReset:
        pd__restart(pd);
        pd->received_id = 0u;
        pd__send(pd, PdControl_Accept, 0, 0u);
        pd__enter(pd, PdState_WaitCaps, now_ms + PdSourceCapsMs);
        return;
    case PdControl_GotoMin:
    case PdControl_Ping:
    case PdControl_NotSupported:
        return;
    default:
        pd__refuse(pd);
        return;
    }
}

static void pd__attach(Pd *pd, bool on_cc2, U32 now_ms) {
    *pd = (Pd){.on_cc2 = on_cc2, .cc_changed_ms = now_ms, .revision = 2u, .received_id = 0xFFu};
    pd__enter(pd, PdState_WaitCaps, now_ms + PdSourceCapsMs);
}

// CC levels, 0 being open. Call every millisecond.
static void pd_cc(Pd *pd, U8 cc1, U8 cc2, U32 now_ms) {
    bool detached = pd->state == PdState_Detached;
    bool present = detached ? (cc1 != 0u) != (cc2 != 0u) : (pd->on_cc2 ? cc2 : cc1) != 0u;
    if (present != detached) pd->cc_changed_ms = now_ms;
    U32 stable_ms = now_ms - pd->cc_changed_ms;
    if (detached && stable_ms >= PdAttachMs) pd__attach(pd, cc2 != 0u, now_ms);
    if (!detached && stable_ms >= PdDetachMs) *pd = (Pd){.cc_changed_ms = now_ms};
}

// The source reset everything: VBUS drops to 0 V, returns at 5 V, and its
// capabilities follow.
static void pd_hard_reset(Pd *pd, U32 now_ms) {
    if (pd->state == PdState_Detached) return;
    pd__attach(pd, pd->on_cc2, now_ms);
    pd->deadline_ms = now_ms + 3u * PdSourceCapsMs;
}

// One message with a good CRC.
static void pd_receive(Pd *pd, U8 const *message, U32 size, U32 now_ms) {
    if (pd->state == PdState_Detached || size < 2u) return;
    U16 header = read_le16(message);
    U8 type = header & 0x1Fu;
    U8 id = (header >> 9) & 7u;
    U32 count = (header >> 12) & 7u;
    bool extended = (header >> 15) != 0u;
    bool control = count == 0u && !extended;

    if (control && type == PdControl_GoodCrc) {
        if (pd->message_size != 0u && pd->sent && id == pd->send_id) pd__acknowledged(pd);
        return;
    }
    pd->acknowledge = (U16)(PdControl_GoodCrc | (header & (3u << 6)) | (id << 9));

    bool repeated = id == pd->received_id && !(control && type == PdControl_SoftReset);
    if (repeated || (!extended && size < 2u + 4u * count)) return;
    pd->received_id = id;
    // An answer also proves that our message arrived.
    bool answer = control && (type == PdControl_Accept || type == PdControl_Reject || type == PdControl_Wait);
    if (answer && pd->message_size != 0u && pd->sent) pd__acknowledged(pd);

    if (control) {
        pd__control(pd, type, now_ms);
    } else if (!extended && type == PdData_SourceCaps) {
        pd->revision = (U8)Min((header >> 6) & 3u, 2u);
        pd__source_caps(pd, message + 2u, count, now_ms);
    } else if (pd->revision >= 2u && (extended || type == PdData_Vendor)) {
        pd__refuse(pd);
    }
}

static void pd__timeout(Pd *pd, U32 now_ms) {
    switch (pd->state) {
    case PdState_AskAgain:
        pd__request(pd, now_ms);
        return;
    case PdState_WaitCaps:
    case PdState_WaitAccept:
    case PdState_WaitPower:
    case PdState_SoftReset:
        pd__soft_reset(pd, now_ms);
        return;
    default:
        return;
    }
}

// Runs the timers, and writes the next message to send. Returns its size, or 0.
// Call every millisecond, and right after a reception or transmission.
static U32 pd_transmit(Pd *pd, U8 *message, U32 now_ms) {
    if (pd->state == PdState_Detached) return 0u;
    if (pd->acknowledge != 0u) {
        write_le16(message, pd->acknowledge);
        pd->acknowledge = 0u;
        return 2u;
    }
    if (pd__reached(now_ms, pd->deadline_ms)) pd__timeout(pd, now_ms);
    if (pd->message_size == 0u || (pd->sent && now_ms - pd->sent_ms < PdAcknowledgeMs)) return 0u;
    if (pd->sends_left == 0u) {
        pd->message_size = 0u;
        return 0u;
    }
    pd->sends_left--;
    pd->sent = true;
    pd->sent_ms = now_ms;
    for (U32 i = 0u; i < pd->message_size; i++) message[i] = pd->message[i];
    return pd->message_size;
}

#endif
