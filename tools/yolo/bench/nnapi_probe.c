// NNAPI probe: can uid shell run an INT8 conv model on qti-dsp?
// Usage: nnapi_probe MODEL [ACCELERATOR]
// ACCELERATOR defaults to qti-dsp. disallow_nnapi_cpu=1 (no CPU fallback).
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct TfLiteModel TfLiteModel;
typedef struct TfLiteInterpreterOptions TfLiteInterpreterOptions;
typedef struct TfLiteInterpreter TfLiteInterpreter;
typedef struct TfLiteTensor TfLiteTensor;
typedef struct TfLiteDelegate TfLiteDelegate;
typedef int TfLiteStatus;

// Mirrors TfLiteNnapiDelegateOptions from the AAR header.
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

extern TfLiteModel *TfLiteModelCreateFromFile(const char *path);
extern void TfLiteModelDelete(TfLiteModel *model);
extern TfLiteInterpreterOptions *TfLiteInterpreterOptionsCreate(void);
extern void TfLiteInterpreterOptionsAddDelegate(TfLiteInterpreterOptions *options, TfLiteDelegate *delegate);
extern void TfLiteInterpreterOptionsDelete(TfLiteInterpreterOptions *options);
extern TfLiteDelegate *TfLiteNnapiDelegateCreate(const NnapiOptions *options);
extern void TfLiteNnapiDelegateDelete(TfLiteDelegate *delegate);
extern TfLiteInterpreter *TfLiteInterpreterCreate(const TfLiteModel *model, const TfLiteInterpreterOptions *options);
extern void TfLiteInterpreterDelete(TfLiteInterpreter *interpreter);
extern TfLiteStatus TfLiteInterpreterAllocateTensors(TfLiteInterpreter *interpreter);
extern TfLiteTensor *TfLiteInterpreterGetInputTensor(const TfLiteInterpreter *interpreter, int index);
extern const TfLiteTensor *TfLiteInterpreterGetOutputTensor(const TfLiteInterpreter *interpreter, int index);
extern TfLiteStatus TfLiteInterpreterInvoke(TfLiteInterpreter *interpreter);
extern size_t TfLiteTensorByteSize(const TfLiteTensor *tensor);
extern TfLiteStatus TfLiteTensorCopyFromBuffer(TfLiteTensor *tensor, const void *data, size_t size);
extern TfLiteStatus TfLiteTensorCopyToBuffer(const TfLiteTensor *tensor, void *data, size_t size);

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL [ACCELERATOR]\n", argv[0]); return 2; }
    const char *accel = argc > 2 ? argv[2] : "qti-dsp";
    TfLiteModel *model = TfLiteModelCreateFromFile(argv[1]);
    if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }
    TfLiteInterpreterOptions *options = TfLiteInterpreterOptionsCreate();
    NnapiOptions nn;
    memset(&nn, 0, sizeof(nn));
    nn.execution_preference = 1; // kFastSingleAnswer
    nn.accelerator_name = accel;
    nn.disallow_nnapi_cpu = 1;   // no CPU fallback: success means real acceleration
    nn.max_number_delegated_partitions = 0;
    TfLiteDelegate *delegate = TfLiteNnapiDelegateCreate(&nn);
    if (!delegate) { fprintf(stderr, "NNAPI delegate creation FAILED for %s\n", accel); return 1; }
    TfLiteInterpreterOptionsAddDelegate(options, delegate);
    TfLiteInterpreter *interpreter = TfLiteInterpreterCreate(model, options);
    if (!interpreter) { fprintf(stderr, "interpreter create FAILED for %s\n", accel); return 1; }
    if (TfLiteInterpreterAllocateTensors(interpreter) != 0) {
        fprintf(stderr, "AllocateTensors FAILED for %s\n", accel); return 1;
    }
    TfLiteTensor *input = TfLiteInterpreterGetInputTensor(interpreter, 0);
    size_t in_bytes = TfLiteTensorByteSize(input);
    void *in_data = calloc(1, in_bytes);
    memset(in_data, 64, in_bytes);
    TfLiteStatus rc = TfLiteTensorCopyFromBuffer(input, in_data, in_bytes);
    if (rc != 0) { fprintf(stderr, "CopyFromBuffer failed rc=%d\n", rc); return 1; }
    rc = TfLiteInterpreterInvoke(interpreter);
    printf("accelerator=%s invoke_rc=%d\n", accel, rc);
    if (rc == 0) {
        const TfLiteTensor *output = TfLiteInterpreterGetOutputTensor(interpreter, 0);
        size_t out_bytes = TfLiteTensorByteSize(output);
        unsigned char *out = malloc(out_bytes);
        TfLiteTensorCopyToBuffer(output, out, out_bytes);
        printf("output_bytes=%zu first=%u,%u,%u,%u\n", out_bytes, out[0], out[1], out[2], out[3]);
    }
    TfLiteInterpreterDelete(interpreter);
    TfLiteInterpreterOptionsDelete(options);
    TfLiteNnapiDelegateDelete(delegate);
    TfLiteModelDelete(model);
    return rc == 0 ? 0 : 1;
}
