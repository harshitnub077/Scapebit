// A thin wrapper so Python can run llama.cpp's real Q4_0 matmul. No math happens here.
//
// ggml sizes read "backwards": a tensor [k, out] is `out` rows of `k` values stored one after another.
#include <stdio.h>
#include <string.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

enum { PATH_REPACK = 0, PATH_LLAMAFILE = 1, PATH_VECDOT = 2 };
enum { OK = 0, NO_MEMORY = 1, NOT_REPACKABLE = 2, WORK_TOO_SMALL = 3, FAILED = 4, NO_LLAMAFILE = 5 };

const char * sb_version(void) { return SB_VERSION; }

// llama.cpp compiles this path out on ARM chips that have the i8mm or SVE instructions.
int sb_has_llamafile(void) { return ggml_cpu_has_llamafile(); }

// ggml logs one debug line per repacked tensor. Keep warnings and errors only.
static void log_problems(enum ggml_log_level level, const char * text, void * data) {
    (void) data;
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// The quantizer llama.cpp uses for Q4_0 model files (no importance matrix).
void sb_quantize_q4_0(const float * w, void * blocks, int64_t k, int64_t rows) {
    ggml_quantize_chunk(GGML_TYPE_Q4_0, w, blocks, 0, rows, k, NULL);
}

// The quantizer the CPU kernels apply to their input at run time.
void sb_quantize_q8_0(const float * x, void * blocks, int64_t k, int64_t rows) {
    ggml_cpu_init();
    const size_t row = ggml_row_size(GGML_TYPE_Q8_0, k);
    for (int64_t i = 0; i < rows; i++) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + i * k, (char *) blocks + i * row, k);
    }
}

// The special buffer type that rearranges Q4_0 weights as they are loaded ("CPU_REPACK").
static ggml_backend_buffer_type_t repack_buffer_type(void) {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    ggml_backend_dev_get_extra_bufts_t get =
        (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!get) return NULL;
    for (ggml_backend_buffer_type_t * b = get(ggml_backend_reg_dev_get(reg, 0)); b && *b; b++) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) return *b;
    }
    return NULL;
}

// y[batch, out] = x[batch, k] @ W[out, k].T with W given as Q4_0 blocks.
//
// y, packed and work are also inputs: whatever they hold becomes the old memory contents that the
// kernel has to overwrite. That is what the dirty-memory test needs. `packed` (the size of the
// blocks) is used only by PATH_REPACK.
int sb_mul_mat(int path, int threads, int64_t k, int64_t out, int64_t batch,
               const void * blocks, const float * x, float * y,
               const void * packed, void * work, size_t work_size) {
    ggml_log_set(log_problems, NULL);
    ggml_cpu_init();
    if (path == PATH_LLAMAFILE && !ggml_cpu_has_llamafile()) return NO_LLAMAFILE;

    const size_t w_size = ggml_row_size(GGML_TYPE_Q4_0, k) * out;
    const size_t x_size = sizeof(float) * k * batch, y_size = sizeof(float) * out * batch;
    int status = FAILED;
    ggml_backend_buffer_t buffer = NULL;

    struct ggml_init_params with_data = {
        w_size + x_size + y_size + 16 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096, NULL, false };
    struct ggml_init_params no_data = { 4 * ggml_tensor_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(with_data);
    struct ggml_context * wctx = ggml_init(no_data);
    if (!ctx || !wctx) { status = NO_MEMORY; goto done; }

    struct ggml_tensor * w;
    if (path == PATH_REPACK) {
        ggml_backend_buffer_type_t buft = repack_buffer_type();
        if (!buft) { status = NOT_REPACKABLE; goto done; }
        w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_0, k, out);
        buffer = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
        if (!buffer) { status = NO_MEMORY; goto done; }
        if (!w->extra) { status = NOT_REPACKABLE; goto done; }   // no repacked kernel for this shape or CPU
        memcpy(w->data, packed, w_size);                         // old contents
        ggml_backend_tensor_set(w, blocks, 0, w_size);           // this call does the repacking
    } else {
        w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, out);
        memcpy(w->data, blocks, w_size);
    }

    struct ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, batch);
    memcpy(xt->data, x, x_size);
    struct ggml_tensor * yt = ggml_mul_mat(ctx, w, xt);
    memcpy(yt->data, y, y_size);                                 // old contents

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, yt);
    struct ggml_cplan plan = ggml_graph_plan(graph, threads, NULL);
    if (plan.work_size > work_size) { status = WORK_TOO_SMALL; goto done; }
    plan.work_data = work;
    plan.use_ref = path == PATH_VECDOT;                          // skips llamafile, uses vec_dot
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) goto done;
    memcpy(y, yt->data, y_size);
    status = OK;

done:
    if (buffer) ggml_backend_buffer_free(buffer);
    if (wctx) ggml_free(wctx);
    if (ctx) ggml_free(ctx);
    return status;
}
