using System;
using System.Diagnostics;
using System.Runtime.InteropServices;

public static class CudaOverlapProbe
{
    const int CU_STREAM_NON_BLOCKING = 1;

    [DllImport("nvcuda.dll")]
    static extern int cuInit(uint flags);

    [DllImport("nvcuda.dll")]
    static extern int cuDeviceGet(out IntPtr device, int ordinal);

    [DllImport("nvcuda.dll")]
    static extern int cuCtxCreate_v2(out IntPtr ctx, uint flags, IntPtr dev);

    [DllImport("nvcuda.dll")]
    static extern int cuCtxSetCurrent(IntPtr ctx);

    [DllImport("nvcuda.dll")]
    static extern int cuCtxDestroy_v2(IntPtr ctx);

    [DllImport("nvcuda.dll", CharSet = CharSet.Ansi)]
    static extern int cuModuleLoadData(out IntPtr module, string image);

    [DllImport("nvcuda.dll")]
    static extern int cuModuleUnload(IntPtr module);

    [DllImport("nvcuda.dll", CharSet = CharSet.Ansi)]
    static extern int cuModuleGetFunction(out IntPtr func, IntPtr module, string name);

    [DllImport("nvcuda.dll")]
    static extern int cuMemAlloc_v2(out IntPtr dptr, UIntPtr size);

    [DllImport("nvcuda.dll")]
    static extern int cuMemFree_v2(IntPtr dptr);

    [DllImport("nvcuda.dll")]
    static extern int cuStreamCreate(out IntPtr stream, uint flags);

    [DllImport("nvcuda.dll")]
    static extern int cuStreamSynchronize(IntPtr stream);

    [DllImport("nvcuda.dll")]
    static extern int cuStreamDestroy_v2(IntPtr stream);

    [DllImport("nvcuda.dll")]
    static extern int cuLaunchKernel(
        IntPtr f,
        uint gx, uint gy, uint gz,
        uint bx, uint by, uint bz,
        uint sharedMem,
        IntPtr stream,
        IntPtr kernelParams,
        IntPtr extra);

    [DllImport("nvcuda.dll", CharSet = CharSet.Ansi)]
    static extern int cuGetErrorName(int code, out IntPtr str);

    static void Check(int code, string what)
    {
        if (code == 0) return;
        IntPtr name = IntPtr.Zero;
        cuGetErrorName(code, out name);
        string s = name == IntPtr.Zero ? "?" : Marshal.PtrToStringAnsi(name);
        throw new Exception(what + " failed: " + code + " (" + s + ")");
    }

    // 单线程、单 workgroup、纯整数循环，尽量只占一个 SM。
    const string PTX = @"
.version 8.0
.target sm_80
.address_size 64

.visible .entry spin(
    .param .u64 out,
    .param .u32 iters
)
{
    .reg .pred %p1;
    .reg .u32 %r1, %r2, %r3;
    .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [iters];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, 0;
LOOP:
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p1, %r3, %r1;
    @%p1 bra LOOP;
    st.global.u32 [%rd1], %r3;
    ret;
}
";

    static double RunPair(IntPtr func, IntPtr dptr, IntPtr s0, IntPtr s1, IntPtr kp, uint iters, bool parallel)
    {
        var sw = Stopwatch.StartNew();
        Check(cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, s0, kp, IntPtr.Zero), "launch0");
        if (parallel)
        {
            Check(cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, s1, kp, IntPtr.Zero), "launch1");
            Check(cuStreamSynchronize(s0), "sync0");
            Check(cuStreamSynchronize(s1), "sync1");
        }
        else
        {
            Check(cuStreamSynchronize(s0), "sync0");
            Check(cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, s1, kp, IntPtr.Zero), "launch1");
            Check(cuStreamSynchronize(s1), "sync1");
        }
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds;
    }

    static double MeasureLaunch(IntPtr func, IntPtr s0, IntPtr kp, int n, bool syncEach)
    {
        for (int i = 0; i < 20; i++)
        {
            Check(cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, s0, kp, IntPtr.Zero), "warmup launch");
            if (syncEach) Check(cuStreamSynchronize(s0), "warmup sync");
        }
        Check(cuStreamSynchronize(s0), "warmup final sync");

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < n; i++)
        {
            Check(cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, s0, kp, IntPtr.Zero), "latency launch");
            if (syncEach) Check(cuStreamSynchronize(s0), "latency sync");
        }
        Check(cuStreamSynchronize(s0), "latency final sync");
        sw.Stop();
        return sw.Elapsed.TotalMilliseconds * 1000.0 / n;
    }

    public static void Run()
    {
        Check(cuInit(0), "cuInit");
        IntPtr dev = IntPtr.Zero;
        Check(cuDeviceGet(out dev, 0), "cuDeviceGet");
        IntPtr ctx = IntPtr.Zero;
        Check(cuCtxCreate_v2(out ctx, 0, dev), "cuCtxCreate");
        Check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

        IntPtr module = IntPtr.Zero;
        Check(cuModuleLoadData(out module, PTX), "cuModuleLoadData");
        IntPtr func = IntPtr.Zero;
        Check(cuModuleGetFunction(out func, module, "spin"), "cuModuleGetFunction");

        IntPtr dptr = IntPtr.Zero;
        Check(cuMemAlloc_v2(out dptr, (UIntPtr)4), "cuMemAlloc");
        IntPtr s0 = IntPtr.Zero, s1 = IntPtr.Zero;
        Check(cuStreamCreate(out s0, CU_STREAM_NON_BLOCKING), "cuStreamCreate0");
        Check(cuStreamCreate(out s1, CU_STREAM_NON_BLOCKING), "cuStreamCreate1");

        uint iters = 50_000_000;
        IntPtr argOut = Marshal.AllocHGlobal(IntPtr.Size);
        IntPtr argIters = Marshal.AllocHGlobal(4);
        Marshal.WriteIntPtr(argOut, dptr);
        Marshal.WriteInt32(argIters, (int)iters);
        IntPtr kp = Marshal.AllocHGlobal(IntPtr.Size * 2);
        Marshal.WriteIntPtr(kp, argOut);
        Marshal.WriteIntPtr(kp, IntPtr.Size, argIters);

        // 预热
        for (int i = 0; i < 3; i++)
        {
            RunPair(func, dptr, s0, s1, kp, 1_000_000, false);
        }

        double serial = double.MaxValue;
        double parallel = double.MaxValue;
        for (int i = 0; i < 10; i++)
        {
            serial = Math.Min(serial, RunPair(func, dptr, s0, s1, kp, iters, false));
            parallel = Math.Min(parallel, RunPair(func, dptr, s0, s1, kp, iters, true));
        }
        Console.WriteLine("CUDA driver streams: spin x2, iters=" + iters);
        Console.WriteLine("  serial   = " + serial.ToString("F3") + " ms");
        Console.WriteLine("  parallel = " + parallel.ToString("F3") + " ms");
        Console.WriteLine("  speedup  = " + (serial / parallel).ToString("F2") + "x");

        // 启动延迟：同一 PTX，spin 只跑 1 次，单纯看 cuLaunchKernel 提交成本。
        Marshal.WriteInt32(argIters, 1);
        double enqueueUs = MeasureLaunch(func, s0, kp, 1000, false);
        double roundTripUs = MeasureLaunch(func, s0, kp, 200, true);
        Console.WriteLine("CUDA driver launch latency: 1 block / 1 thread / spin iters=1");
        Console.WriteLine("  enqueue 1000 then sync = " + enqueueUs.ToString("F2") + " us/launch");
        Console.WriteLine("  launch + sync each     = " + roundTripUs.ToString("F2") + " us/launch");

        Marshal.FreeHGlobal(kp);
        Marshal.FreeHGlobal(argOut);
        Marshal.FreeHGlobal(argIters);
        Check(cuMemFree_v2(dptr), "cuMemFree");
        Check(cuStreamDestroy_v2(s0), "destroy0");
        Check(cuStreamDestroy_v2(s1), "destroy1");
        Check(cuModuleUnload(module), "moduleUnload");
        Check(cuCtxDestroy_v2(ctx), "ctxDestroy");
    }
}
