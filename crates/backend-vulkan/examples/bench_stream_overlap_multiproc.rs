//! 双进程重叠基准（host 提交串行性对照）。
//!
//! 父进程起两个独立的子进程，各自创建自己的 Vulkan device / stream / buffer：
//! - 串行：先跑完 conv 子进程，再跑第二个 conv 子进程，时间相加；
//! - 并行：两个子进程同时 ready，父进程放行，测“从放行到两者都结束”的墙钟。
//!
//! 这样两个提交分别在不同的 host 线程/进程里，能区分“同一线程提交被串行”与
//! “GPU/驱动本身不允许重叠”。性能基准，不进 conformance。

use gpulib_core::{upload_f32, BindingKind, Buffer, Device, Kernel, KernelSource};
use gpulib_vulkan::VulkanDevice;
use std::fs;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CONV_TILED_SPV: &[u8] = include_bytes!("../../../kernels/conv_tiled.spv");
const REPEATS: usize = 8;

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Workload {
    bufs: Vec<Buffer>,
    groups: [u32; 3],
}

fn make_workload(dev: &VulkanDevice) -> Workload {
    let (cin, cout, h, w, batch) = (4096usize, 32usize, 16usize, 16usize, 1usize);
    let (ih, iw) = (h / 2, w / 2);
    let words = cin / 4 * 9;

    let inp = vec![0.01f32; batch * cin * ih * iw];
    let wgt = vec![0x0101_0101u32; cout * words];
    let scale = vec![0.5f32; cout];
    let bias = vec![0.0f32; cout];
    let ga = vec![1.0f32; cout];
    let gb = vec![0.0f32; cout];

    let buf_f32 = |data: &[f32]| {
        let b = dev.create_buffer(data.len() * 4).expect("分配");
        upload_f32(dev, b, data).expect("上传");
        b
    };
    let b_inp = buf_f32(&inp);
    let b_wgt = {
        let b = dev.create_buffer(wgt.len() * 4).expect("分配 wgt");
        dev.upload(b, &u32_bytes(&wgt)).expect("上传 wgt");
        b
    };
    let b_scale = buf_f32(&scale);
    let b_bias = buf_f32(&bias);
    let b_ga = buf_f32(&ga);
    let b_gb = buf_f32(&gb);
    let b_out = dev
        .create_buffer(batch * cout * h * w * 4)
        .expect("分配 out");
    let params: Vec<u32> = vec![
        cout as u32,
        cin as u32,
        h as u32,
        w as u32,
        words as u32,
        batch as u32,
    ];
    let b_params = {
        let b = dev.create_buffer(params.len() * 4).expect("分配 P");
        dev.upload(b, &u32_bytes(&params)).expect("上传 P");
        b
    };

    let blocks = cout / 32;
    let per_img = (w / 16) * (h / 16) * blocks;
    Workload {
        bufs: vec![b_inp, b_wgt, b_scale, b_bias, b_ga, b_gb, b_out, b_params],
        groups: [(per_img * batch) as u32, 1, 1],
    }
}

fn child(role: &str, dir: &Path) {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    let w = make_workload(&dev);
    let pipe = dev
        .compile(&Kernel {
            source: KernelSource::SpirV(spv_words(CONV_TILED_SPV)),
            entry: "main".to_string(),
            workgroup: [128, 1, 1],
            bindings: vec![
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Storage,
                BindingKind::Uniform,
            ],
        })
        .expect("编译 conv_tiled");
    let stream = dev.create_stream().expect("创建 stream");

    for _ in 0..3 {
        stream
            .dispatch(pipe, &w.bufs, w.groups)
            .expect("预热 dispatch");
    }
    stream.sync().expect("预热 sync");

    fs::write(dir.join("ready"), role.as_bytes()).expect("写 ready");
    let go = dir.join("go");
    while !go.exists() {
        std::thread::sleep(Duration::from_millis(1));
    }

    let start = Instant::now();
    for _ in 0..REPEATS {
        stream.dispatch(pipe, &w.bufs, w.groups).expect("dispatch");
    }
    let e = stream.submit().expect("submit");
    stream.wait(e).expect("wait");
    let ms = start.elapsed().as_secs_f64() * 1e3;
    fs::write(dir.join("result"), format!("{ms:.6}")).expect("写 result");
}

fn spawn_child(exe: &Path, role: &str, dir: &Path) -> Child {
    Command::new(exe)
        .arg("child")
        .arg(role)
        .arg(dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("启动子进程")
}

fn wait_file(path: &Path, timeout: Duration) {
    let start = Instant::now();
    while !path.exists() {
        if start.elapsed() > timeout {
            panic!("等待 {} 超时", path.display());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn read_result(dir: &Path) -> f64 {
    fs::read_to_string(dir.join("result"))
        .expect("读 result")
        .trim()
        .parse()
        .expect("解析 result")
}

fn run_one(exe: &Path, parent_dir: &Path, name: &str) -> f64 {
    let dir = parent_dir.join(name);
    fs::create_dir_all(&dir).expect("创建目录");
    let mut child = spawn_child(exe, name, &dir);
    wait_file(&dir.join("ready"), Duration::from_secs(30));
    fs::write(dir.join("go"), b"1").expect("写 go");
    child.wait().expect("等待子进程");
    read_result(&dir)
}

fn main() {
    let exe = std::env::current_exe().expect("当前 exe");
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "child" {
        child(&args[2], Path::new(&args[3]));
        return;
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("gpulib-multiproc-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&dir).expect("创建根目录");

    println!("双进程（各自独立 VkDevice / stream）：CONV_TILED × {REPEATS}");

    let serial_a = run_one(&exe, &dir, "serial-a");
    let serial_b = run_one(&exe, &dir, "serial-b");
    let serial = serial_a + serial_b;

    let parallel = run_parallel(&exe, &dir);

    let speedup = serial / parallel;
    println!("  串行两个进程：{:>8.3} ms", serial);
    println!("  并行两个进程：{:>8.3} ms", parallel);
    println!("  speedup（串行/并行）：{:>5.2}×", speedup);
    if speedup >= 1.2 {
        println!("  结论：跨进程能重叠；同线程提交/单设备上下文是之前不重叠的原因。");
    } else {
        println!("  结论：跨进程也不重叠；问题不在 host 提交线程，而在 GPU/驱动调度。");
    }

    let _ = fs::remove_dir_all(&dir);
}

fn run_parallel(exe: &Path, root: &Path) -> f64 {
    let dir_a = root.join("parallel-a");
    let dir_b = root.join("parallel-b");
    fs::create_dir_all(&dir_a).expect("创建 parallel-a");
    fs::create_dir_all(&dir_b).expect("创建 parallel-b");

    let mut a = spawn_child(exe, "parallel-a", &dir_a);
    let mut b = spawn_child(exe, "parallel-b", &dir_b);
    wait_file(&dir_a.join("ready"), Duration::from_secs(30));
    wait_file(&dir_b.join("ready"), Duration::from_secs(30));

    let start = Instant::now();
    fs::write(dir_a.join("go"), b"1").expect("写 go a");
    fs::write(dir_b.join("go"), b"1").expect("写 go b");
    a.wait().expect("等待 parallel-a");
    b.wait().expect("等待 parallel-b");
    start.elapsed().as_secs_f64() * 1e3
}
