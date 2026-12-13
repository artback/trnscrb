/*
 * Real implementation of the trnscrb ONNX Runtime bridge.
 *
 * dlopen()s libonnxruntime and drives the OrtApi vtable — no link-time
 * dependency on the runtime, so the package builds and CI runs everywhere;
 * when the library is missing at runtime, every entry reports a clean
 * "not found" error and the Swift side degrades (tests skip, the app
 * disables the ONNX-backed features).
 *
 * Library discovery order:
 *   1. $TRNSCRB_ONNXRUNTIME_LIB — absolute path (pip wheel, test harness).
 *   2. Platform candidates: the bundled dylib (@rpath) on macOS, the plain
 *      soname on Linux (LD_LIBRARY_PATH / system dirs).
 *
 * The vendored onnxruntime_c_api.h (ORT 1.31) provides the struct layout;
 * GetApi(ORT_API_VERSION) requires a runtime that supports API 31
 * (onnxruntime >= 1.31). Newer runtimes stay compatible — the vtable is
 * versioned and forward-compatible.
 */
#include "onnx_shim.h"

#include "onnxruntime_c_api.h"

#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The tokenized embed contract (sentence-transformers ONNX export). */
#define EMBED_INPUT_IDS_NAME "input_ids"
#define EMBED_ATTENTION_MASK_NAME "attention_mask"

#define ORX_NAME_MAX 512
#define ORX_MAX_IO 64
#define ORX_MAX_INPUTS 16
#define ORX_MAX_RANK 8

/* A loaded session: the graph, its IO names, and the static output dim. */
struct trnscrb_orx_session {
    OrtEnv* env;
    OrtSessionOptions* options;
    OrtSession* session;
    char* input_names; /* heap array of input_names_count ORX_NAME_MAX blocks */
    int input_names_count;
    int default_input_index; /* -1 when no single-input default */
    char* output_names;
    int output_names_count;
    int default_output_index; /* -1 when no single-output default */
    int output_dim; /* static last dim of the default output, or -1 */
};

static void* g_lib = NULL;
static const OrtApi* g_api = NULL;
static char g_last_error[1024];
static int g_last_error_set = 0;

void trnscrb_orx_outputs_free(trnscrb_orx_output* outputs, int n);

static const char* set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
    g_last_error_set = 1;
    return g_last_error;
}

const char* trnscrb_orx_last_error(void) {
    return g_last_error_set ? g_last_error : NULL;
}

/* ── library + API bootstrap ──────────────────────────────────────────── */

static void* load_library(const char** tried) {
    const char* override = getenv("TRNSCRB_ONNXRUNTIME_LIB");
    if (override && override[0]) {
        void* h = dlopen(override, RTLD_NOW | RTLD_LOCAL);
        if (h) {
            return h;
        }
        *tried = override;
        set_error("onnxruntime: dlopen(\"%s\") failed: %s", override, dlerror());
        return NULL;
    }
#if defined(__APPLE__)
    static const char* candidates[] = {
        "@rpath/libonnxruntime.1.dylib",
        "libonnxruntime.1.dylib",
        "libonnxruntime.dylib",
        // Homebrew installs: dyld does not search the Cellar or /usr/local/lib
        // for a bare dylib name, so name the usual keg paths explicitly. A
        // missing entry just falls through to the next candidate.
        "/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.dylib",
        "/usr/local/opt/onnxruntime/lib/libonnxruntime.dylib",
        "/opt/homebrew/lib/libonnxruntime.dylib",
        "/usr/local/lib/libonnxruntime.dylib",
    };
#else
    static const char* candidates[] = {
        "libonnxruntime.so",
        "libonnxruntime.so.1",
    };
#endif
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        void* h = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (h) {
            return h;
        }
        *tried = candidates[i];
    }
    set_error(
        "onnxruntime library not found — set TRNSCRB_ONNXRUNTIME_LIB "
        "(tried: %s)",
        *tried);
    return NULL;
}

typedef const OrtApiBase* (*ort_get_api_base_fn)(void);

/* dlopen the library (once) and walk the OrtApiBase to the vtable. */
static int bootstrap_api(void) {
    if (g_api) {
        return 0;
    }
    const char* tried = NULL;
    g_lib = load_library(&tried);
    if (!g_lib) {
        return -1;
    }
    ort_get_api_base_fn get_base = (ort_get_api_base_fn)dlsym(g_lib, "OrtGetApiBase");
    if (!get_base) {
        set_error("onnxruntime: OrtGetApiBase symbol missing: %s", dlerror());
        return -1;
    }
    const OrtApiBase* base = get_base();
    if (!base || !base->GetApi) {
        set_error("onnxruntime: OrtGetApiBase returned an empty base struct");
        return -1;
    }
    g_api = base->GetApi(ORT_API_VERSION);
    if (!g_api) {
        set_error(
            "onnxruntime: runtime does not support API version %d "
            "(needs onnxruntime >= 1.31)",
            (int)ORT_API_VERSION);
        return -1;
    }
    return 0;
}

/* Copy an OrtStatus's message into the error string, then release it.
 * Returns the error string (the message is copied before release). */
static const char* report_status(OrtStatus* status) {
    if (!status) {
        return NULL;
    }
    const char* msg = g_api->GetErrorMessage(status);
    char local[512];
    snprintf(local, sizeof(local), "%s", msg ? msg : "(no message)");
    g_api->ReleaseStatus(status);
    return set_error("onnxruntime: %s", local);
}

/* ── helpers ───────────────────────────────────────────────────────────── */

static int map_onnx_type(int onnx_type) {
    switch (onnx_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return TRNSCRB_ORX_FLOAT32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return TRNSCRB_ORX_INT64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        return TRNSCRB_ORX_INT32;
    default:
        return -1;
    }
}

static int map_input_type(int trnscrb_type) {
    switch (trnscrb_type) {
    case TRNSCRB_ORX_FLOAT32:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case TRNSCRB_ORX_INT64:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    case TRNSCRB_ORX_INT32:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    default:
        return -1;
    }
}

static size_t element_bytes(int onnx_type) {
    switch ((ONNXTensorElementDataType)onnx_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return 8;
    default:
        return 0;
    }
}

/* Copy an ORT-allocated name into `slot`; always frees `value`. */
static int copy_name(OrtAllocator* allocator, char* value, char* slot) {
    if (value) {
        size_t len = strlen(value);
        if (len < ORX_NAME_MAX) {
            memcpy(slot, value, len + 1);
        }
        if (allocator) {
            OrtStatus* free_st = g_api->AllocatorFree(allocator, value);
            if (free_st) {
                g_api->ReleaseStatus(free_st);
            }
        }
        return len < ORX_NAME_MAX ? 0 : -1;
    }
    return 0;
}

/* ── load / unload ─────────────────────────────────────────────────────── */

trnscrb_orx_session* trnscrb_orx_load(
    const char* model_path,
    const char* input_name,
    const char* output_name,
    int intra_op_threads) {
    if (bootstrap_api() != 0) {
        return NULL;
    }
    if (!model_path) {
        set_error("onnxruntime: model_path is NULL");
        return NULL;
    }

    trnscrb_orx_session* s = calloc(1, sizeof(*s));
    if (!s) {
        set_error("onnxruntime: out of memory");
        return NULL;
    }
    s->default_input_index = -1;
    s->default_output_index = -1;
    s->output_dim = -1;

    ;    OrtStatus* st = g_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "trnscrb", &s->env);
    if (report_status(st)) {
        goto fail;
    }

    ;    st = g_api->CreateSessionOptions(&s->options);
    if (report_status(st)) {
        goto fail;
    }
    if (intra_op_threads > 0) {
        st = g_api->SetIntraOpNumThreads(s->options, intra_op_threads);
        if (report_status(st)) {
            goto fail;
        }
    }

    ;    st = g_api->CreateSession(s->env, model_path, s->options, &s->session);
    if (report_status(st)) {
        goto fail;
    }

    /* Cache the graph's IO names; they outlive the allocator. */
    OrtAllocator* allocator = NULL;
    ;    st = g_api->GetAllocatorWithDefaultOptions(&allocator);
    if (report_status(st)) {
        goto fail;
    }

    size_t n_inputs = 0;
    st = g_api->SessionGetInputCount(s->session, &n_inputs);
    if (report_status(st)) {
        goto fail_alloc;
    }
    size_t n_outputs = 0;
    st = g_api->SessionGetOutputCount(s->session, &n_outputs);
    if (report_status(st)) {
        goto fail_alloc;
    }
    if (n_inputs > ORX_MAX_IO || n_outputs > ORX_MAX_IO) {
        set_error("onnxruntime: too many graph IOs (%zu in, %zu out)",
                  n_inputs, n_outputs);
        goto fail_alloc;
    }

    if (n_inputs > 0) {
        s->input_names = calloc(n_inputs, ORX_NAME_MAX);
        if (!s->input_names) {
            set_error("onnxruntime: out of memory");
            goto fail_alloc;
        }
        s->input_names_count = (int)n_inputs;
        for (size_t i = 0; i < n_inputs; i++) {
            char* value = NULL;
            ;        st = g_api->SessionGetInputName(s->session, i, allocator, &value);
            if (report_status(st) ||
                copy_name(allocator, value, s->input_names + i * ORX_NAME_MAX) != 0) {
                set_error("onnxruntime: reading input name %zu failed", i);
                goto fail_alloc;
            }
        }
        if (n_inputs == 1) {
            s->default_input_index = 0;
        }
    }
    if (n_outputs > 0) {
        s->output_names = calloc(n_outputs, ORX_NAME_MAX);
        if (!s->output_names) {
            set_error("onnxruntime: out of memory");
            goto fail_alloc;
        }
        s->output_names_count = (int)n_outputs;
        for (size_t i = 0; i < n_outputs; i++) {
            char* value = NULL;
            st = g_api->SessionGetOutputName(s->session, i, allocator, &value);
            if (report_status(st) ||
                copy_name(allocator, value, s->output_names + i * ORX_NAME_MAX) != 0) {
                set_error("onnxruntime: reading output name %zu failed", i);
                goto fail_alloc;
            }
        }
        if (n_outputs == 1) {
            s->default_output_index = 0;
        }
    }
    /* The default allocator is owned by the runtime; the header says the
     * handle returned by GetAllocatorWithDefaultOptions must NOT be freed.
     * (Strings it allocated are still freed via AllocatorFree below.) */

    if (input_name && input_name[0]) {
        int found = -1;
        for (int i = 0; i < s->input_names_count; i++) {
            if (strcmp(s->input_names + i * ORX_NAME_MAX, input_name) == 0) {
                found = i;
                break;
            }
        }
        if (found < 0) {
            set_error("onnxruntime: input \"%s\" is not a graph input", input_name);
            goto fail_names;
        }
        s->default_input_index = found;
    }
    if (output_name && output_name[0]) {
        int found = -1;
        for (int i = 0; i < s->output_names_count; i++) {
            if (strcmp(s->output_names + i * ORX_NAME_MAX, output_name) == 0) {
                found = i;
                break;
            }
        }
        if (found < 0) {
            set_error("onnxruntime: output \"%s\" is not a graph output", output_name);
            goto fail_names;
        }
        s->default_output_index = found;
    }

    /* Static output dim of the default output (last dim, -1 when dynamic). */
    if (s->default_output_index >= 0) {
        OrtTypeInfo* type_info = NULL;
        st = g_api->SessionGetOutputTypeInfo(
            s->session, (size_t)s->default_output_index, &type_info);
        if (!report_status(st) && type_info) {
            const OrtTensorTypeAndShapeInfo* tensor_info = NULL;
            st = g_api->CastTypeInfoToTensorInfo(type_info, &tensor_info);
            if (!report_status(st) && tensor_info) {
                size_t ndims = 0;
                st = g_api->GetDimensionsCount(tensor_info, &ndims);
                if (!report_status(st) && ndims > 0) {
                    int64_t dims[ORX_MAX_RANK] = {0};
                    size_t take = ndims > ORX_MAX_RANK ? ORX_MAX_RANK : ndims;
                    st = g_api->GetDimensions(tensor_info, dims, take);
                    if (!report_status(st) && dims[take - 1] > 0) {
                        s->output_dim = (int)dims[take - 1];
                    }
                    /* tensor_info is a cast of type_info (the same object) —
                     * only the type_info below is released. */
                }
            }
            g_api->ReleaseTypeInfo(type_info);
        }
    }

    return s;

fail_names:
    free(s->input_names);
    free(s->output_names);
    s->input_names = NULL;
    s->output_names = NULL;
fail_alloc:
fail:
    if (s->session) {
        g_api->ReleaseSession(s->session);
    }
    if (s->options) {
        g_api->ReleaseSessionOptions(s->options);
    }
    if (s->env) {
        g_api->ReleaseEnv(s->env);
    }
    free(s->input_names);
    free(s->output_names);
    free(s);
    return NULL;
}

void trnscrb_orx_unload(const trnscrb_orx_session* session) {
    if (!session || !g_api) {
        return;
    }
    trnscrb_orx_session* s = (trnscrb_orx_session*)session;
    if (s->session) {
        g_api->ReleaseSession(s->session);
        s->session = NULL;
    }
    if (s->options) {
        g_api->ReleaseSessionOptions(s->options);
        s->options = NULL;
    }
    if (s->env) {
        g_api->ReleaseEnv(s->env);
        s->env = NULL;
    }
    free(s->input_names);
    s->input_names = NULL;
    free(s->output_names);
    s->output_names = NULL;
}

int trnscrb_orx_output_dim(const trnscrb_orx_session* session) {
    if (!session) {
        return -1;
    }
    return ((const trnscrb_orx_session*)session)->output_dim;
}

int trnscrb_orx_num_outputs(const trnscrb_orx_session* session) {
    if (!session) {
        return 0;
    }
    return ((const trnscrb_orx_session*)session)->output_names_count;
}

/* ── run paths ─────────────────────────────────────────────────────────── */

/* Create a tensor view over caller-owned row-major data (no ORT-side copy).
 * `len` is the byte size of `data`; ORT validates it against shape*type. */
static OrtStatus* create_tensor(
    const void* data,
    size_t len,
    const int64_t* shape,
    size_t ndims,
    int onnx_type,
    OrtValue** out) {
    OrtMemoryInfo* mem = NULL;
    OrtStatus* st = g_api->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeCPU, &mem);
    if (st) {
        return st;
    }
    st = g_api->CreateTensorWithDataAsOrtValue(
        mem, (void*)data, len, shape, ndims,
        (ONNXTensorElementDataType)onnx_type, out);
    g_api->ReleaseMemoryInfo(mem);
    return st;
}

/* Fill `outputs` (n_out entries) from ORT values; validate all before
 * writing any, per the contract. */
static int fill_outputs(
    trnscrb_orx_session* s,
    const OrtValue* const* values,
    int n_out,
    trnscrb_orx_output* outputs) {
    int onnx_types[ORX_MAX_IO];
    size_t elem_counts[ORX_MAX_IO];
    size_t elem_bytes_arr[ORX_MAX_IO];
    int64_t dims[ORX_MAX_IO][ORX_MAX_RANK];
    size_t ndims[ORX_MAX_IO];

    for (int i = 0; i < n_out; i++) {
        OrtTensorTypeAndShapeInfo* info = NULL;
        OrtStatus* st = g_api->GetTensorTypeAndShape(values[i], &info);
        if (st) {
            report_status(st);
            return -1;
        }
        ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        st = g_api->GetTensorElementType(info, &type);
        if (!st && map_onnx_type(type) < 0) {
            g_api->ReleaseTensorTypeAndShapeInfo(info);
            set_error("onnxruntime: unsupported output element type %d", type);
            return -1;
        }
        size_t nd = 0;
        st = g_api->GetDimensionsCount(info, &nd);
        if (st) {
            g_api->ReleaseTensorTypeAndShapeInfo(info);
            report_status(st);
            return -1;
        }
        ndims[i] = nd > ORX_MAX_RANK ? ORX_MAX_RANK : nd;
        for (size_t d = 0; d < ORX_MAX_RANK; d++) {
            dims[i][d] = 0;
        }
        if (ndims[i] > 0) {
            st = g_api->GetDimensions(info, dims[i], ndims[i]);
        }
        g_api->ReleaseTensorTypeAndShapeInfo(info);
        if (st) {
            report_status(st);
            return -1;
        }
        size_t elems = 1;
        for (size_t d = 0; d < ndims[i]; d++) {
            if (dims[i][d] < 0) {
                set_error("onnxruntime: dynamic output dimension (output %d, dim %d)",
                          i, (int)d);
                return -1;
            }
            elems *= (size_t)dims[i][d];
        }
        onnx_types[i] = type;
        elem_counts[i] = elems;
        elem_bytes_arr[i] = element_bytes(type);
    }

    int i;
    for (i = 0; i < n_out; i++) {
        outputs[i].name = NULL;
        outputs[i].shape = NULL;
        outputs[i].data = NULL;
        outputs[i].type = map_onnx_type(onnx_types[i]);
        outputs[i].num_elems = (int64_t)elem_counts[i];
        outputs[i].num_dims = (int64_t)ndims[i];
        if (elem_counts[i] > 0) {
            outputs[i].data = malloc(elem_counts[i] * elem_bytes_arr[i]);
            if (!outputs[i].data) {
                goto partial_fail;
            }
            const void* src = NULL;
            OrtStatus* st = g_api->GetTensorData(values[i], &src);
            if (st) {
                report_status(st);
                goto partial_fail;
            }
            if (!src) {
                set_error("onnxruntime: GetTensorData returned no data for output %d", i);
                goto partial_fail;
            }
            memcpy(outputs[i].data, src, elem_counts[i] * elem_bytes_arr[i]);
        }
        if (ndims[i] > 0) {
            outputs[i].shape = malloc(ndims[i] * sizeof(int64_t));
            if (!outputs[i].shape) {
                goto partial_fail;
            }
            memcpy(outputs[i].shape, dims[i], ndims[i] * sizeof(int64_t));
        }
        if (s->output_names && i < s->output_names_count) {
            outputs[i].name = strdup(s->output_names + i * ORX_NAME_MAX);
        }
    }
    return 0;

partial_fail:
    if (!g_last_error_set) {
        set_error("onnxruntime: out of memory");
    }
    trnscrb_orx_outputs_free(outputs, i);
    return -1;
}

static const char* resolve_input_name(
    const trnscrb_orx_session* s, const char* name) {
    if (name && name[0]) {
        return name;
    }
    if (s->default_input_index >= 0 && s->input_names) {
        return s->input_names + s->default_input_index * ORX_NAME_MAX;
    }
    return NULL;
}

int trnscrb_orx_run(
    const trnscrb_orx_session* session,
    const trnscrb_orx_tensor* inputs,
    int n_inputs,
    trnscrb_orx_output* outputs,
    int* n_outputs) {
    if (!session || !g_api || !outputs || !n_outputs) {
        set_error("onnxruntime: run: NULL argument");
        return -1;
    }
    trnscrb_orx_session* s = (trnscrb_orx_session*)session;
    if (n_inputs < 1 || n_inputs > ORX_MAX_INPUTS) {
        set_error("onnxruntime: run: bad input count %d", n_inputs);
        return -1;
    }

    const char* in_names[ORX_MAX_INPUTS];
    OrtValue* in_values[ORX_MAX_INPUTS] = {NULL};
    int n_in = 0;
    for (int i = 0; i < n_inputs; i++) {
        const trnscrb_orx_tensor* t = &inputs[i];
        int onnx_type = map_input_type((int)t->type);
        if (onnx_type < 0) {
            set_error("onnxruntime: run: unsupported input type %d", (int)t->type);
            goto done;
        }
        const char* name = resolve_input_name(s, t->name);
        if (!name) {
            set_error(
                "onnxruntime: run: input %d has no name and the graph has no "
                "single-input default",
                i);
            goto done;
        }
        if (t->num_dims < 0 || t->num_dims > ORX_MAX_RANK) {
            set_error("onnxruntime: run: input %d rank out of range", i);
            goto done;
        }
        OrtStatus* st = create_tensor(
            t->data, (size_t)t->num_elems * element_bytes(onnx_type), t->shape,
            (size_t)t->num_dims, onnx_type, &in_values[i]);
        if (st) {
            report_status(st);
            goto done;
        }
        in_names[i] = name;
        n_in++;
    }

    int n_out = s->output_names_count;
    int ok = 0;
    OrtValue* ort_out[ORX_MAX_IO] = {NULL};
    const char* out_names[ORX_MAX_IO];
    for (int i = 0; i < n_out && i < ORX_MAX_IO; i++) {
        out_names[i] = s->output_names + i * ORX_NAME_MAX;
    }
    OrtStatus* st = g_api->Run(
        s->session, NULL, in_names, (const OrtValue* const*)in_values, (size_t)n_in,
        (const char* const*)out_names, (size_t)n_out, ort_out);
    if (st) {
        report_status(st);
        goto done;
    }
    if (fill_outputs(s, (const OrtValue* const*)ort_out, n_out, outputs) == 0) {
        *n_outputs = n_out;
        ok = 1;
    }

done:
    for (int i = 0; i < n_in; i++) {
        if (in_values[i]) {
            g_api->ReleaseValue(in_values[i]);
        }
    }
    for (int i = 0; i < n_out; i++) {
        if (ort_out[i]) {
            g_api->ReleaseValue(ort_out[i]);
        }
    }
    return ok ? 0 : -1;
}

int trnscrb_orx_embed(
    const trnscrb_orx_session* session,
    const int64_t* input_ids,
    const int32_t* attention_mask,
    int n,
    int seq_len,
    float* out) {
    if (!session || !g_api || !out) {
        set_error("onnxruntime: embed: NULL argument");
        return -1;
    }
    trnscrb_orx_session* s = (trnscrb_orx_session*)session;
    if (n < 1 || seq_len < 1 || !input_ids || !attention_mask) {
        set_error("onnxruntime: embed: bad batch");
        return -1;
    }
    if (s->output_dim < 0) {
        set_error("onnxruntime: embed: output dim not statically known — use the run path");
        return -1;
    }
    if (s->default_output_index < 0) {
        set_error("onnxruntime: embed: no default output (pass output_name at load)");
        return -1;
    }

    int64_t shape[2] = {n, seq_len};
    OrtValue* ids_val = NULL;
    OrtValue* mask_val = NULL;
    OrtValue* ort_out = NULL;
    int ok = 0;

    OrtStatus* st = create_tensor(
        input_ids, (size_t)n * (size_t)seq_len * sizeof(int64_t), shape, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ids_val);
    if (st) {
        report_status(st);
        goto done;
    }
    st = create_tensor(
        attention_mask, (size_t)n * (size_t)seq_len * sizeof(int32_t), shape, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &mask_val);
    if (st) {
        report_status(st);
        goto done;
    }

    const char* in_names[2] = {EMBED_INPUT_IDS_NAME, EMBED_ATTENTION_MASK_NAME};
    const OrtValue* in_values[2] = {ids_val, mask_val};
    const char* out_names[1] = {s->output_names + s->default_output_index * ORX_NAME_MAX};
    st = g_api->Run(
        s->session, NULL, in_names, in_values, 2, out_names, 1, &ort_out);
    if (st) {
        report_status(st);
        goto done;
    }

    OrtTensorTypeAndShapeInfo* info = NULL;
    st = g_api->GetTensorTypeAndShape(ort_out, &info);
    if (st) {
        report_status(st);
        goto done;
    }
    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t nd = 0;
    int64_t dims[ORX_MAX_RANK] = {0};
    size_t take = 0;
    size_t elems = 1;
    int dynamic = 0;
    st = g_api->GetTensorElementType(info, &type);
    if (!st) {
        st = g_api->GetDimensionsCount(info, &nd);
    }
    if (!st && nd > 0) {
        take = nd > ORX_MAX_RANK ? ORX_MAX_RANK : nd;
        st = g_api->GetDimensions(info, dims, take);
    }
    if (!st) {
        for (size_t d = 0; d < take; d++) {
            if (dims[d] < 0) {
                dynamic = 1;
                break;
            }
            elems *= (size_t)dims[d];
        }
    }
    g_api->ReleaseTensorTypeAndShapeInfo(info);
    if (dynamic) {
        set_error("onnxruntime: embed: dynamic output shape");
        goto done;
    }
    if (st) {
        report_status(st);
        goto done;
    }
    if (map_onnx_type(type) != TRNSCRB_ORX_FLOAT32) {
        set_error("onnxruntime: embed: output is not float32 (type %d)", type);
        goto done;
    }
    if (elems != (size_t)n * (size_t)s->output_dim) {
        set_error("onnxruntime: embed: output has %zu elements, expected %d",
                  elems, n * s->output_dim);
        goto done;
    }
    {
        const void* src = NULL;
        st = g_api->GetTensorData(ort_out, &src);
        if (st) {
            report_status(st);
            goto done;
        }
        if (!src) {
            set_error("onnxruntime: embed: GetTensorData returned no data");
            goto done;
        }
        memcpy(out, src, (size_t)n * (size_t)s->output_dim * sizeof(float));
    }
    ok = 1;

done:
    if (ids_val) {
        g_api->ReleaseValue(ids_val);
    }
    if (mask_val) {
        g_api->ReleaseValue(mask_val);
    }
    if (ort_out) {
        g_api->ReleaseValue(ort_out);
    }
    return ok ? 0 : -1;
}

void trnscrb_orx_outputs_free(trnscrb_orx_output* outputs, int n) {
    if (!outputs) {
        return;
    }
    for (int i = 0; i < n; i++) {
        free(outputs[i].name);
        free(outputs[i].shape);
        free(outputs[i].data);
        outputs[i].name = NULL;
        outputs[i].shape = NULL;
        outputs[i].data = NULL;
    }
}