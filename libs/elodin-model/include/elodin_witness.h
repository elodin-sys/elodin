/*
 * Writes Elodin's deterministic witness from C or C++, for `elodin determinism compare` to check
 * against a witness Elodin recorded.
 *
 * A witness holds, at every tick, the bytes of each record of its schema: the JSON schema of a
 * witness Elodin wrote, as `elodin determinism inspect --schema PATH` extracts it. Give a tick
 * every record in the schema's order, between `elodin_witness_begin_tick` and
 * `elodin_witness_end_tick`. The library hashes and writes them as Elodin does, so two runs that
 * add the same bytes have the same root.
 *
 * Threads: use a witness from one thread at a time.
 *
 * Errors: a failed call returns NULL or a nonzero status, and `elodin_model_error` says why.
 * Names returned for a witness stay valid until `elodin_witness_close`.
 */
#ifndef ELODIN_WITNESS_H
#define ELODIN_WITNESS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ElodinWitness ElodinWitness;

/* What a record holds. */
#define ELODIN_WITNESS_KIND_FIELD 0u    /* a batch field's rows */
#define ELODIN_WITNESS_KIND_CHANNEL 1u  /* a hook channel; empty when nothing filled it */
#define ELODIN_WITNESS_KIND_EXTERNAL 2u /* a hook channel kept for replay but never hashed */
#define ELODIN_WITNESS_KIND_DEFERRED 3u /* a hook's deferred writes */
#define ELODIN_WITNESS_KIND_RECORDED 4u /* a byte per row: 1 when the commit recorded it */

/* One record of the schema. */
typedef struct {
    size_t struct_size; /* set to sizeof(ElodinWitnessRecord) before the call */
    size_t stage;       /* index of its stage, for `elodin_witness_stage_name` */
    uint32_t kind;      /* ELODIN_WITNESS_KIND_* */
    const char *name;
    int64_t batch;      /* index of the batch whose rows it has; -1 for deferred writes */
    size_t index;       /* index of the field in its batch, or of the channel */
    size_t row_bytes;   /* bytes per row; 0 for deferred writes */
    uint32_t hashed;    /* nonzero when the tick's digest covers it */
} ElodinWitnessRecord;

/* Creates the witness file at `path` and writes its header. `schema_json` is the witness schema;
 * `labels_json`, NULL for none, is the labels object: build, start_timestamp and hooks. With
 * `raw` nonzero, every tick's bytes are kept as well as its digests. NULL on failure. */
ElodinWitness *elodin_witness_open(const char *path,
                                   const char *schema_json,
                                   size_t schema_json_len,
                                   const char *labels_json,
                                   size_t labels_json_len,
                                   uint32_t raw);

/* Stages of a tick, in order, as the schema names them. NULL for a stage out of range. */
size_t elodin_witness_stage_count(const ElodinWitness *witness);
const char *elodin_witness_stage_name(const ElodinWitness *witness, size_t stage);
/* Records of a tick, in the order a tick adds them. */
size_t elodin_witness_record_count(const ElodinWitness *witness);
int elodin_witness_record_info(const ElodinWitness *witness,
                               size_t record,
                               ElodinWitnessRecord *output);

/* Starts a tick. Its digest covers `timestamp` minus the labels' `start_timestamp` (0 by default),
 * so use the reference run's start and tick period. */
int elodin_witness_begin_tick(ElodinWitness *witness, uint64_t tick, int64_t timestamp);
/* Adds the tick's next record. `bytes` may be NULL when `size` is 0. */
int elodin_witness_add_record(ElodinWitness *witness, const void *bytes, size_t size);
/* Hashes and writes the tick; fails unless it has every record of the schema. */
int elodin_witness_end_tick(ElodinWitness *witness);
/* Ticks written so far. */
uint64_t elodin_witness_ticks(const ElodinWitness *witness);

/* Writes the trailer, with `failure` when the run failed (NULL for none), and closes the file.
 * When `root_hex` is not NULL, it receives the run's 64-digit hex root and a NUL, so
 * `root_hex_capacity` must be at least 65. */
int elodin_witness_finish(ElodinWitness *witness,
                          const char *failure,
                          char *root_hex,
                          size_t root_hex_capacity);

/* Frees the witness, finished or not; an unfinished file has no trailer. NULL is allowed. */
void elodin_witness_close(ElodinWitness *witness);

#ifdef __cplusplus
}
#endif

#endif
