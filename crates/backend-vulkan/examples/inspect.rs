//! 打印当前 Vulkan 设备已经启用的能力（`gpulib-core` 的 `Caps`）。
//!
//! 用途：调参/选 kernel 前先看设备；不要靠猜。没有 Vulkan 设备时明确失败。

use gpulib_core::Device;
use gpulib_vulkan::VulkanDevice;

fn main() {
    let dev = VulkanDevice::new().expect("创建 Vulkan 设备");
    let caps = dev.caps();

    println!("backend: {}", dev.name());
    println!("device: {}", caps.device_name);
    println!("api: {}", caps.api_version);
    println!();
    println!("subgroup_ops: {}", caps.subgroup_ops);
    println!("subgroup_shuffle: {}", caps.subgroup_shuffle);
    println!("cooperative_matrix: {}", caps.cooperative_matrix);
    println!("timestamp: {}", caps.timestamp);
    println!("push_constants: {}", caps.push_constants);
    println!("multi_queue: {}", caps.multi_queue);
    println!("timeline: {}", caps.timeline);
    println!("graph: {}", caps.graph);
    println!("f16: {}", caps.f16);
    println!("bf16: {}", caps.bf16);
    println!("fp8: {}", caps.fp8);
    println!("int8_dot: {}", caps.int8_dot);
    println!("descriptor_indexing: {}", caps.descriptor_indexing);
    println!();
    println!("max_workgroup: {:?}", caps.max_workgroup);
    println!("max_dispatch: {:?}", caps.max_dispatch);
    println!(
        "max_storage_buffer_range: {}",
        caps.max_storage_buffer_range
    );
    println!("max_push_constant_size: {}", caps.max_push_constant_size);
}
