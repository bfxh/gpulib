//! 对照：同一个 conv_tiled.wgsl 在 wgpu 上的性能。
//!
//! wgpu 只作为 dev 依赖（不进 gpulib 运行时），用来回答「gpulib 是否比 wgpu 快」。
//! 规模与 gpulib 的 bench_conv 完全一致：cin=cout=256、h=w=256、batch=1。

use std::borrow::Cow;
use std::time::Instant;

const WGSL: &str = include_str!("../../../kernels/conv_tiled.wgsl");

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("需要可用的 wgpu 适配器");
    println!("wgpu adapter：{:?}", adapter.get_info());
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("创建 device");

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("conv_tiled"),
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
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            storage(0, true),  // inp
            storage(1, true),  // wgt
            storage(2, true),  // scale
            storage(3, true),  // bias
            storage(4, true),  // ga
            storage(5, true),  // gb
            storage(6, false), // out
            wgpu::BindGroupLayoutEntry {
                binding: 7,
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
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let (cin, cout, h, w, batch) = (256usize, 256usize, 256usize, 256usize, 1usize);
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9;

    let storage_buf = |len: usize| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let b_inp = storage_buf(batch * cin * ih * iw);
    let b_wgt = storage_buf(cout * words);
    let b_scale = storage_buf(cout);
    let b_bias = storage_buf(cout);
    let b_ga = storage_buf(cout);
    let b_gb = storage_buf(cout);
    let b_out = storage_buf(batch * cout * h * w);
    // uniform：6 个 u32，按 WGSL uniform 规则补齐到 32 字节
    let b_params = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 32,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let f32_bytes = |v: f32| v.to_le_bytes();
    queue.write_buffer(&b_inp, 0, &vec![0.01f32.to_le_bytes(); batch * cin * ih * iw].concat());
    queue.write_buffer(&b_wgt, 0, &vec![0x0101_0101u32.to_le_bytes(); cout * words].concat());
    queue.write_buffer(&b_scale, 0, &vec![f32_bytes(0.5); cout].concat());
    queue.write_buffer(&b_bias, 0, &vec![f32_bytes(0.0); cout].concat());
    queue.write_buffer(&b_ga, 0, &vec![f32_bytes(1.0); cout].concat());
    queue.write_buffer(&b_gb, 0, &vec![f32_bytes(0.0); cout].concat());
    let mut params = Vec::new();
    for v in [cout, cin, h, w, words, batch] {
        params.extend_from_slice(&(v as u32).to_le_bytes());
    }
    params.resize(32, 0);
    queue.write_buffer(&b_params, 0, &params);

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_inp.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_wgt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_scale.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_bias.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_ga.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_gb.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: b_out.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: b_params.as_entire_binding() },
        ],
    });

    let blocks = cout / 32;
    let per_img = (w / 16) * (h / 16) * blocks;
    let groups = (per_img * batch) as u32;

    let mut run = |n: usize| {
        let start = Instant::now();
        for _ in 0..n {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            queue.submit([enc.finish()]);
        }
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll");
        start.elapsed().as_secs_f64()
    };
    run(3); // 预热
    let iters = 10usize;
    let secs = run(iters);

    let flops = 2.0 * cout as f64 * h as f64 * w as f64 * cin as f64 * 9.0 * iters as f64;
    let gflops = flops / secs / 1e9;
    println!(
        "wgpu CONV_TILED cin={cin} cout={cout} h={h} w={w}｜workgroups {groups}｜{iters} 次｜{:.2} ms/次｜**{gflops:.1} GFLOPS**",
        secs / iters as f64 * 1e3
    );
}
