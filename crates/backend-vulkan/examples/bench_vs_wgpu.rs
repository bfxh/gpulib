//! gpulib vs wgpu：同一个 `sum_trit` 在两个实现上的直接对比。
//!
//! # 为什么这个对比是公平的
//!
//! - **同一个 kernel 源**：`kernels/sum_trit.wgsl`
//!   - gpulib 用 naga 预编译的 `sum_trit.spv`（生成期一次）
//!   - wgpu 用同一个 WGSL 源，运行时编译
//! - **同一份数据**：pos/neg 各 n 个 word，输出 n 个 u32
//! - **同一口径**：dispatch → 同步 → 计时；批处理为 N 次 dispatch 后一次等待
//!
//! # 测两个规模
//!
//! - 小（64K words，256 KB）：固定开销主导，暴露两边的派发成本差异
//! - 大（4M words，16 MB）：吞吐主导，看计算路径是否等价
//!
//! 注意：wgpu 的实例/设备创建与 shader 编译成本不计入（只测执行）。

use std::borrow::Cow;
use std::time::Instant;

use gpulib_core::{BindingKind, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;

const WGSL: &str = include_str!("../../../kernels/sum_trit.wgsl");
const SPV: &[u8] = include_bytes!("../../../kernels/sum_trit.spv");

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32s_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bench<F: Fn()>(iters: usize, f: F) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    // ---------- gpulib ----------
    let dev = VulkanDevice::new().expect("gpulib 设备");
    println!("gpulib 设备：{}", dev.name());

    let pipe_g = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(SPV)),
            entry: "main".to_string(),
            workgroup: [256, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("gpulib 编译 sum_trit");

    // ---------- wgpu ----------
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("wgpu 适配器");
    let info = adapter.get_info();
    println!("wgpu 适配器：{} ({:?})", info.name, info.backend);
    let (wdev, wqueue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("wgpu device");

    let shader = wdev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sum_trit"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WGSL)),
    });

    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = wdev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            storage(0, true),
            storage(1, true),
            storage(2, false),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = wdev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipe_w = wdev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    println!("\n  规模      | gpulib 单次 | wgpu 单次 | 倍数 | gpulib 批 N=32 | wgpu 批 N=32 | 倍数");
    println!("  ----------|-------------|-----------|------|----------------|--------------|------");

    for &(label, n) in &[("64K words", 65_536usize), ("4M words", 4_194_304)] {
        // ---- gpulib 缓冲 ----
        let pos = vec![0x5555_5555u32; n];
        let neg = vec![0xAAAA_AAAAu32; n];
        let b_pos = dev.create_buffer(n * 4).expect("pos");
        let b_neg = dev.create_buffer(n * 4).expect("neg");
        dev.upload(b_pos, &u32s_bytes(&pos)).expect("上传 pos");
        dev.upload(b_neg, &u32s_bytes(&neg)).expect("上传 neg");
        let b_out_g = dev.create_buffer(n * 4).expect("out");
        let mut pb = Vec::new();
        pb.extend_from_slice(&(n as u32).to_le_bytes());
        pb.extend_from_slice(&0u32.to_le_bytes());
        pb.extend_from_slice(&0u32.to_le_bytes());
        pb.extend_from_slice(&0u32.to_le_bytes());
        let b_p_g = dev.create_buffer(16).expect("params");
        dev.upload(b_p_g, &pb).expect("上传 params");

        let g = [(n as u32).div_ceil(256), 1, 1];

        let t_g1 = bench(20, || {
            dev.dispatch(pipe_g, &[b_pos, b_neg, b_out_g, b_p_g], g)
                .expect("派发");
            dev.sync().expect("同步");
        });
        let batch = 32usize;
        let t_gn = bench(10, || {
            for _ in 0..batch {
                dev.dispatch(pipe_g, &[b_pos, b_neg, b_out_g, b_p_g], g)
                    .expect("派发");
            }
            dev.sync().expect("同步");
        }) / batch as f64;

        // ---- wgpu 缓冲 ----
        let wstorage = |len: usize, read_only: bool| {
            wdev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (len * 4) as u64,
                usage: if read_only {
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                } else {
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC
                },
                mapped_at_creation: false,
            })
        };
        let w_pos = wstorage(n, true);
        let w_neg = wstorage(n, true);
        let w_out = wstorage(n, false);
        let w_p = wdev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        wqueue.write_buffer(&w_pos, 0, &u32s_bytes(&pos));
        wqueue.write_buffer(&w_neg, 0, &u32s_bytes(&neg));
        wqueue.write_buffer(&w_p, 0, &pb);

        let bg = wdev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: w_pos.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_neg.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_p.as_entire_binding(),
                },
            ],
        });

        let run_w = |times: usize| {
            let start = Instant::now();
            for _ in 0..times {
                let mut enc =
                    wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipe_w);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(g[0], g[1], g[2]);
                }
                wqueue.submit([enc.finish()]);
            }
            wdev.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll");
            start.elapsed().as_secs_f64()
        };

        let t_w1 = bench(20, || {
            run_w(1);
        });
        let t_wn = bench(10, || {
            run_w(batch);
        }) / batch as f64;

        println!(
            "  {:>9} | {:>8.1} us | {:>6.1} us | {:>4.2}x | {:>11.1} us | {:>9.1} us | {:>4.2}x",
            label,
            t_g1 * 1e6,
            t_w1 * 1e6,
            t_w1 / t_g1,
            t_gn * 1e6,
            t_wn * 1e6,
            t_wn / t_gn
        );
    }

    println!("\n  「倍数」= wgpu / gpulib，>1 表示 gpulib 更快。");
}
