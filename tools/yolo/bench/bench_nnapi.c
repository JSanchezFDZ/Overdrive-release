// Latency benchmark for one .tflite model through the LiteRT C API, linked
// against the exact libtensorflowlite_jni.so the app ships (LiteRT 1.4.2), so
// the kernels, XNNPACK build and default delegates match production.
//
// bench_nnapi MODEL INPUT.f32 OUTPUT.f32 WARMUP RUNS ACCELERATOR [MAX_PARTITIONS]
// Adds the NNAPI delegate with accelerator_name = ACCELERATOR (e.g. qti-dsp,
// qti-gpu, qti-default, or "default" for NNAPI's automatic choice) and
// disallow_nnapi_cpu = 1, so TFLite built-in kernels handle the rest.
// MAX_PARTITIONS maps to max_number_delegated_partitions (0 = no limit).
// INPUT.f32 holds one input tensor in the model's own layout (NCHW or NHWC,
// float32); OUTPUT.f32 receives the output of the last run.
// Prints one JSON object on stdout.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

typedef struct TfLiteModel TfLiteModel;
typedef struct TfLiteInterpreterOptions TfLiteInterpreterOptions;
typedef struct TfLiteInterpreter TfLiteInterpreter;
typedef struct TfLiteTensor TfLiteTensor;
typedef struct TfLiteDelegate TfLiteDelegate;
typedef int TfLiteStatus;  // kTfLiteOk == 0

typedef struct {
    int execution_preference;
    const char *accelerator_name;
    const char *cache_dir;
    const char *model_token;
    int disallow_nnapi_cpu;
    int allow_fp16;
    int max_number_delegated_partitions;
    void *nnapi_support_library_handle;
} NnapiOptions;
extern TfLiteDelegate *TfLiteNnapiDelegateCreate(const NnapiOptions *options);
extern void TfLiteNnapiDelegateDelete(TfLiteDelegate *delegate);
// TfLiteXNNPackDelegateOptions starts with num_threads; the rest is opaque here.
// Oversized on purpose: the library fills its own (smaller) layout through the
// hidden result pointer, and only reads its own layout back.
typedef struct {
    int32_t num_threads;
    uint32_t flags;
    unsigned char opaque[248];
} XnnpackOptions;

extern TfLiteModel *TfLiteModelCreateFromFile(const char *path);
extern void TfLiteModelDelete(TfLiteModel *model);
extern TfLiteInterpreterOptions *TfLiteInterpreterOptionsCreate(void);
extern void TfLiteInterpreterOptionsSetNumThreads(TfLiteInterpreterOptions *options, int32_t num_threads);
extern void TfLiteInterpreterOptionsDelete(TfLiteInterpreterOptions *options);
extern void TfLiteInterpreterOptionsAddDelegate(TfLiteInterpreterOptions *options, TfLiteDelegate *delegate);
extern XnnpackOptions TfLiteXNNPackDelegateOptionsDefault(void);
extern TfLiteDelegate *TfLiteXNNPackDelegateCreate(const XnnpackOptions *options);
extern void TfLiteXNNPackDelegateDelete(TfLiteDelegate *delegate);
extern TfLiteInterpreter *TfLiteInterpreterCreate(const TfLiteModel *model, const TfLiteInterpreterOptions *options);
extern void TfLiteInterpreterDelete(TfLiteInterpreter *interpreter);
extern TfLiteStatus TfLiteInterpreterAllocateTensors(TfLiteInterpreter *interpreter);
extern TfLiteTensor *TfLiteInterpreterGetInputTensor(const TfLiteInterpreter *interpreter, int32_t index);
extern const TfLiteTensor *TfLiteInterpreterGetOutputTensor(const TfLiteInterpreter *interpreter, int32_t index);
extern TfLiteStatus TfLiteInterpreterInvoke(TfLiteInterpreter *interpreter);
extern size_t TfLiteTensorByteSize(const TfLiteTensor *tensor);
extern TfLiteStatus TfLiteTensorCopyFromBuffer(TfLiteTensor *tensor, const void *data, size_t size);
extern TfLiteStatus TfLiteTensorCopyToBuffer(const TfLiteTensor *tensor, void *data, size_t size);

static double now_ms(clockid_t clock) {
    struct timespec ts;
    clock_gettime(clock, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double percentile(const double *sorted, int n, double p) {
    double rank = p / 100.0 * (n - 1);
    int lo = (int)rank;
    int hi = lo + 1 < n ? lo + 1 : lo;
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
}

static void *read_file(const char *path, size_t expected) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *buf = malloc(expected);
    size_t got = buf ? fread(buf, 1, expected, f) : 0;
    int extra = fgetc(f) != EOF;
    fclose(f);
    if (got != expected || extra) {
        free(buf);
        return NULL;
    }
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s MODEL INPUT.f32 OUTPUT.f32 WARMUP RUNS ACCELERATOR\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1], *input_path = argv[2], *output_path = argv[3];
    int warmup = atoi(argv[4]), runs = atoi(argv[5]); const char *accelerator = argv[6];
    int maxpart = argc > 7 ? atoi(argv[7]) : 0;
    if (runs <= 0 || warmup < 0) {
        fprintf(stderr, "WARMUP >= 0, RUNS > 0 and THREADS > 0 required\n");
        return 2;
    }

    double init_start = now_ms(CLOCK_MONOTONIC);
    TfLiteModel *model = TfLiteModelCreateFromFile(model_path);
    if (!model) { fprintf(stderr, "cannot load %s\n", model_path); return 1; }
    TfLiteInterpreterOptions *options = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(options, 1);
    NnapiOptions nn;
    memset(&nn, 0, sizeof(nn));
    nn.execution_preference = 2;
    nn.accelerator_name = (strcmp(accelerator, "default") == 0) ? NULL : accelerator;
    if (strcmp(accelerator, "default") == 0) nn.execution_preference = -1;
    nn.disallow_nnapi_cpu = 1;
    nn.max_number_delegated_partitions = maxpart;
    TfLiteDelegate *delegate = TfLiteNnapiDelegateCreate(&nn);
    if (!delegate) { fprintf(stderr, "NNAPI delegate creation failed\n"); return 1; }
    TfLiteInterpreterOptionsAddDelegate(options, delegate);
    TfLiteInterpreter *interpreter = TfLiteInterpreterCreate(model, options);
    if (!interpreter || TfLiteInterpreterAllocateTensors(interpreter) != 0) {
        fprintf(stderr, "interpreter setup failed\n");
        return 1;
    }
    double init_ms = now_ms(CLOCK_MONOTONIC) - init_start;

    TfLiteTensor *input = TfLiteInterpreterGetInputTensor(interpreter, 0);
    size_t in_bytes = TfLiteTensorByteSize(input);
    void *in_data = read_file(input_path, in_bytes);
    if (!in_data) { fprintf(stderr, "%s must hold exactly %zu bytes\n", input_path, in_bytes); return 1; }

    for (int i = 0; i < warmup; i++) {
        if (TfLiteTensorCopyFromBuffer(input, in_data, in_bytes) != 0 || TfLiteInterpreterInvoke(interpreter) != 0) {
            fprintf(stderr, "warmup invoke failed\n");
            return 1;
        }
    }

    double *wall = calloc(runs, sizeof(double)), *cpu = calloc(runs, sizeof(double));
    for (int i = 0; i < runs; i++) {
        double w0 = now_ms(CLOCK_MONOTONIC), c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID);
        if (TfLiteTensorCopyFromBuffer(input, in_data, in_bytes) != 0 || TfLiteInterpreterInvoke(interpreter) != 0) {
            fprintf(stderr, "invoke %d failed\n", i);
            return 1;
        }
        cpu[i] = now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0;
        wall[i] = now_ms(CLOCK_MONOTONIC) - w0;
    }

    const TfLiteTensor *output = TfLiteInterpreterGetOutputTensor(interpreter, 0);
    size_t out_bytes = TfLiteTensorByteSize(output);
    void *out_data = malloc(out_bytes);
    TfLiteTensorCopyToBuffer(output, out_data, out_bytes);
    FILE *out = fopen(output_path, "wb");
    if (!out || fwrite(out_data, 1, out_bytes, out) != out_bytes) { fprintf(stderr, "cannot write %s\n", output_path); return 1; }
    fclose(out);

    double wall_sum = 0, cpu_sum = 0;
    for (int i = 0; i < runs; i++) { wall_sum += wall[i]; cpu_sum += cpu[i]; }
    qsort(wall, runs, sizeof(double), cmp_double);
    qsort(cpu, runs, sizeof(double), cmp_double);
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    printf("{\"model\":\"%s\",\"accelerator\":\"%s\",\"warmup\":%d,\"runs\":%d,\"init_ms\":%.2f,"
           "\"wall_ms\":{\"min\":%.2f,\"p50\":%.2f,\"p90\":%.2f,\"p99\":%.2f,\"max\":%.2f,\"mean\":%.2f},"
           "\"cpu_ms\":{\"p50\":%.2f,\"p90\":%.2f,\"mean\":%.2f},\"max_rss_kb\":%ld}\n",
           model_path, accelerator, warmup, runs, init_ms,
           wall[0], percentile(wall, runs, 50), percentile(wall, runs, 90), percentile(wall, runs, 99),
           wall[runs - 1], wall_sum / runs,
           percentile(cpu, runs, 50), percentile(cpu, runs, 90), cpu_sum / runs, usage.ru_maxrss);

    free(in_data); free(out_data); free(wall); free(cpu);
    TfLiteInterpreterDelete(interpreter);
    TfLiteInterpreterOptionsDelete(options);
    TfLiteNnapiDelegateDelete(delegate);
    TfLiteModelDelete(model);
    return 0;
}
