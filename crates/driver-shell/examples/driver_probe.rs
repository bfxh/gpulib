//! 最小壳子探针：只打印当前通道状态，不打开任何设备。

use gpulib_driver_shell::{DriverChannel, ShellChannel};

fn main() {
    match ShellChannel::new().probe() {
        Ok(info) => println!(
            "driver channel: vendor={}, version={}, signed_required={}",
            info.vendor, info.version, info.signed_required
        ),
        Err(err) => println!("driver channel: {err}"),
    }
}
