// Minimal OpenCL 1.2 loader (MIT) - only what pc_cfd_gpu.cpp needs.
// Resolves the entry points at run time from the GPU driver's own OpenCL library,
// so building needs no OpenCL SDK, CUDA Toolkit, headers or import library.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__APPLE__)
#include <OpenCL/opencl.h>
static inline void cl_load() {}
#else

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef int64_t  cl_long;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef cl_uint  cl_bool;
typedef struct _cl_platform_id*   cl_platform_id;
typedef struct _cl_device_id*     cl_device_id;
typedef struct _cl_context*       cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*           cl_mem;
typedef struct _cl_program*       cl_program;
typedef struct _cl_kernel*        cl_kernel;
typedef struct _cl_event*         cl_event;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_device_type;

#define CL_SUCCESS                0
#define CL_TRUE                   1
#define CL_DEVICE_TYPE_GPU        (1u << 2)
#define CL_PLATFORM_NAME          0x0902
#define CL_DEVICE_TYPE_ALL        0xFFFFFFFFu
#define CL_DEVICE_TYPE            0x1000
#define CL_DEVICE_NAME            0x102B
#define CL_DEVICE_EXTENSIONS      0x1030
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_PROGRAM_BUILD_LOG      0x1183
#define CL_MEM_READ_WRITE         (1u << 0)
#define CL_MEM_READ_ONLY          (1u << 2)
#define CL_MEM_COPY_HOST_PTR      (1u << 5)
#define CL_QUEUE_PROFILING_ENABLE (1u << 1)
#define CL_PROFILING_COMMAND_START 0x1282
#define CL_PROFILING_COMMAND_END   0x1283

#if defined(_WIN32)
#define CLAPI __stdcall
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryA(const char*);
extern "C" __declspec(dllimport) void* __stdcall GetProcAddress(void*, const char*);
static void* cl_lib_open() { return LoadLibraryA("OpenCL.dll"); }
static void* cl_lib_sym(void* h, const char* n) { return GetProcAddress(h, n); }
#else
#define CLAPI
#include <dlfcn.h>
static void* cl_lib_open() {
    void* h = dlopen("libOpenCL.so.1", RTLD_NOW);
    return h ? h : dlopen("libOpenCL.so", RTLD_NOW);
}
static void* cl_lib_sym(void* h, const char* n) { return dlsym(h, n); }
#endif

typedef void (CLAPI *cl_ctx_cb)(const char*, const void*, size_t, void*);
typedef void (CLAPI *cl_prog_cb)(cl_program, void*);

#define CL_FUNCS(X) \
    X(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id*, cl_uint*)) \
    X(cl_int, clGetPlatformInfo, (cl_platform_id, cl_uint, size_t, void*, size_t*)) \
    X(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*)) \
    X(cl_int, clGetDeviceInfo, (cl_device_id, cl_uint, size_t, void*, size_t*)) \
    X(cl_context, clCreateContext, (const intptr_t*, cl_uint, const cl_device_id*, cl_ctx_cb, void*, cl_int*)) \
    X(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_bitfield, cl_int*)) \
    X(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char**, const size_t*, cl_int*)) \
    X(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id*, const char*, cl_prog_cb, void*)) \
    X(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_uint, size_t, void*, size_t*)) \
    X(cl_kernel, clCreateKernel, (cl_program, const char*, cl_int*)) \
    X(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void*, cl_int*)) \
    X(cl_int, clReleaseMemObject, (cl_mem)) \
    X(cl_int, clReleaseKernel, (cl_kernel)) \
    X(cl_int, clReleaseProgram, (cl_program)) \
    X(cl_int, clReleaseCommandQueue, (cl_command_queue)) \
    X(cl_int, clReleaseContext, (cl_context)) \
    X(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void*)) \
    X(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*)) \
    X(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*)) \
    X(cl_int, clFinish, (cl_command_queue)) \
    X(cl_int, clWaitForEvents, (cl_uint, const cl_event*)) \
    X(cl_int, clReleaseEvent, (cl_event)) \
    X(cl_int, clGetEventProfilingInfo, (cl_event, cl_uint, size_t, void*, size_t*))

#define CL_DECL(R, N, A) static R (CLAPI *N) A = nullptr;
CL_FUNCS(CL_DECL)
#undef CL_DECL

static void cl_load() {
    void* h = cl_lib_open();
    if (!h) { fprintf(stderr, "OpenCL runtime not found. Install or update your GPU driver.\n"); exit(1); }
#define CL_GET(R, N, A) \
    N = reinterpret_cast<R (CLAPI *) A>(cl_lib_sym(h, #N)); \
    if (!N) { fprintf(stderr, "OpenCL runtime is missing %s\n", #N); exit(1); }
    CL_FUNCS(CL_GET)
#undef CL_GET
}
#endif
