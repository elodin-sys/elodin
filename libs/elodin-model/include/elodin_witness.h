/*
 * Elodin deterministic witness writer C ABI, exported by libelodin_model.
 *
 * Writes the canonical ELWITNES version 1 binary format compatible with
 * `elodin determinism compare` and `elodin determinism inspect`.
 */
#ifndef ELODIN_WITNESS_H
#define ELODIN_WITNESS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ElodinWitness ElodinWitness;

#define ELODIN_WITNESS_KIND_FIELD 0u
#define ELODIN_WITNESS_KIND_CHANNEL 1u
#define ELODIN_WITNESS_KIND_EXTERNAL 2u
#define ELODIN_WITNESS_KIND_DEFERRED 3u
#define ELODIN_WITNESS_KIND_RECORDED 4u

typedef struct {
    size_t struct_size; /* set to sizeof(ElodinWitnessRecord) before the call */
    size_t stage;
    uint32_t kind;      /* ELODIN_WITNESS_KIND_* */
    const char *name;
    int64_t batch;      /* -1 when record has no batch */
    size_t index;
    size_t row_bytes;
    uint32_t hashed;    /* nonzero when included in tick/root digests */
} ElodinWitnessRecord;

/* Opens a witness file at `path` with the JSON witness schema. `labels_json` is
 * optional (pass NULL or length 0 for default labels). Returns NULL on failure,
 * and `elodin_model_error()` explains why. */
ElodinWitness *elodin_witness_open(const char *path,
                                   const char *schema_json,
                                   size_t schema_json_len,
                                   const char *labels_json,
                                   size_t labels_json_len,
                                   uint32_t raw);

size_t elodin_witness_stage_count(const ElodinWitness *witness);
const char *elodin_witness_stage_name(const ElodinWitness *witness, size_t stage);
size_t elodin_witness_record_count(const ElodinWitness *witness);
int elodin_witness_record_info(const ElodinWitness *witness,
                               size_t record,
                               ElodinWitnessRecord *output);

/* A tick's digest covers `timestamp` minus the labels' `start_timestamp` (0 by default), so
 * pass the reference run's labels or timestamps relative to its start. */
int elodin_witness_begin_tick(ElodinWitness *witness, uint64_t tick, int64_t timestamp);
int elodin_witness_add_record(ElodinWitness *witness, const void *bytes, size_t size);
int elodin_witness_end_tick(ElodinWitness *witness);
uint64_t elodin_witness_ticks(const ElodinWitness *witness);

/* Writes the trailer and closes the file. `failure` is optional (NULL for none).
 * When `root_hex` is non-NULL, writes the 64-character hex root + NUL terminator
 * (requires `root_hex_capacity >= 65`). */
int elodin_witness_finish(ElodinWitness *witness,
                          const char *failure,
                          char *root_hex,
                          size_t root_hex_capacity);

/* Frees the witness handle. NULL is allowed. */
void elodin_witness_close(ElodinWitness *witness);

#ifdef __cplusplus
}
#endif

#endif
