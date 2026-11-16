//! 内存池 best-fit 验收：碎片场景下**保护大区间**，避免新建块。
//!
//! 构造：让块内出现「1 个大空洞 + 1 个小空洞」，先请求一个小块、再请求一个中等块。
//!   - 首次适配：小块切走大空洞的前半段，中等块就找不到合适区间 → 新建块（2 块）
//!   - best-fit：小块切小空洞，大空洞完整留给中等块 → 仍然 1 块
//!
//! 这个场景是「形状抖动」的缩影：训练里不同 batch shape 交替申请/释放，
//! 首次适配会把大块越切越碎，最终每次大分配都要 `vkAllocateMemory`。

use gpulib_core::Device;
use gpulib_vulkan::VulkanDevice;

const MB: usize = 1_000_000;

fn main() {
    let dev = VulkanDevice::new().expect("创建设备");
    println!("设备：{}", dev.name());

    // 块内布局：X(4MB) A(16MB) Y(4MB) B(4MB)
    // A 与 B 之间隔着存活的 Y，所以释放它们后两个空洞不相邻、不会合并。
    let mx = dev.create_buffer(4 * MB).expect("X");
    let ma = dev.create_buffer(16 * MB).expect("A");
    let my = dev.create_buffer(4 * MB).expect("Y");
    let mb = dev.create_buffer(4 * MB).expect("B");
    dev.sync().expect("同步");

    let s = dev.pool_stats();
    println!(
        "初始：块 {}｜总显存 {:.1} MB｜空闲区间 {}",
        s.chunks,
        s.total_bytes as f64 / 1e6,
        s.free_ranges
    );

    dev.destroy_buffer(ma).expect("释放 A");
    dev.destroy_buffer(mb).expect("释放 B");
    let s = dev.pool_stats();
    println!(
        "释放 A(16MB)+B(4MB) 后：空闲区间 {}（应为 2，说明未合并）",
        s.free_ranges
    );
    assert_eq!(s.free_ranges, 2, "两个空洞应不相邻");
    let before = s.chunks;

    // 小请求 3 MB：best-fit 应切 4 MB 的小空洞，把 16 MB 留完整。
    let small = dev.create_buffer(3 * MB).expect("small");
    // 中等请求 14 MB：只有那个 16 MB 的完整空洞装得下。
    let mid = dev.create_buffer(14 * MB).expect("mid");

    let after = dev.pool_stats();
    println!(
        "申请 3 MB + 14 MB 后：块 {} → {}｜总显存 {:.1} MB｜空闲区间 {}",
        before,
        after.chunks,
        after.total_bytes as f64 / 1e6,
        after.free_ranges
    );
    assert_eq!(
        after.chunks, before,
        "best-fit 应复用现有块；块数增长说明大空洞被小请求切碎（首次适配行为）"
    );

    let _ = dev.destroy_buffer(small);
    let _ = dev.destroy_buffer(mid);
    let _ = dev.destroy_buffer(mx);
    let _ = dev.destroy_buffer(my);
    println!("验收通过：碎片场景下 best-fit 保住了大区间，未新建块");
}
