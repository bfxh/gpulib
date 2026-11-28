//! 特权驱动通道的“壳子”。
//!
//! 这个 crate 不是 GPU backend，也不包含任何 `ioctl` / `DeviceIoControl` /
//! 内核模块加载代码。它只做三件事：
//!
//! 1. 明确“驱动镜像必须签名”这个前置条件；
//! 2. 给未来的签名驱动通道留一个 `DriverChannel` trait；
//! 3. 在没有签名 / 没有实现时，明确返回 `SignatureRequired`，不假装可用。
//!
//! 真正的签名校验由操作系统加载器完成（Linux 内核模块签名 / Windows
//! WHQL 或 attestation），用户态不做“自己写个哈希就算签名”的假验证。

#![deny(unsafe_code)]

use std::fmt;
use std::path::PathBuf;

/// 壳子对外返回的固定提示：需要签名的驱动镜像。
pub const SIGNATURE_REQUIRED: &str = "需要已签名的驱动镜像；当前只有壳子，未实现特权通道";

/// 一个已签名（或声称已签名）的驱动镜像的描述。
///
/// `signature` 只是从构建/安装流程带过来的元数据，**本 crate 不验证它**；
/// 验证责任在 OS 加载器。这里保留字段是为了让未来实现能拿到同一套契约。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedImage {
    pub path: PathBuf,
    pub signer: String,
    pub digest_sha256: [u8; 32],
    pub signature: Vec<u8>,
}

impl SignedImage {
    /// 构造一个签名镜像描述；空签名直接拒绝。
    pub fn new(
        path: impl Into<PathBuf>,
        signer: impl Into<String>,
        digest_sha256: [u8; 32],
        signature: Vec<u8>,
    ) -> Result<Self, DriverError> {
        if signature.is_empty() {
            return Err(DriverError::SignatureRequired(
                "签名字段为空；拒绝打开驱动通道".to_string(),
            ));
        }
        Ok(Self {
            path: path.into(),
            signer: signer.into(),
            digest_sha256,
            signature,
        })
    }
}

/// 驱动通道在 probe 阶段能报告的最小信息。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverInfo {
    pub vendor: String,
    pub version: String,
    pub signed_required: bool,
}

/// 特权通道错误。当前壳子只会产生前两类。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverError {
    /// 没有签名，或签名元数据不完整。
    SignatureRequired(String),
    /// 壳子/平台尚未实现。
    Unsupported(String),
    /// 未来真实实现里的 OS 调用错误。
    Io(String),
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SignatureRequired(s) => write!(f, "SignatureRequired: {s}"),
            Self::Unsupported(s) => write!(f, "Unsupported: {s}"),
            Self::Io(s) => write!(f, "Io: {s}"),
        }
    }
}

impl std::error::Error for DriverError {}

/// 未来的特权命令通道契约。
///
/// 实现这个 trait 的 crate 才允许接触 OS 驱动；`gpulib-cuda`、`gpulib-hip`
/// 等用户态 backend 不实现它。
pub trait DriverChannel {
    /// 探测通道是否存在、驱动版本/签名要求。
    fn probe(&self) -> Result<DriverInfo, DriverError>;

    /// 用已签名镜像打开通道。返回的 session 才能提交命令。
    fn open(&self, image: &SignedImage) -> Result<DriverSession, DriverError>;
}

/// 打开后的特权会话占位；真实实现会在这里持有设备句柄/命令环。
#[derive(Debug)]
pub struct DriverSession {
    _private: (),
}

impl DriverSession {
    /// 提交一段不透明命令。壳子永远拒绝。
    pub fn submit(&self, _commands: &[u8]) -> Result<(), DriverError> {
        Err(DriverError::Unsupported(
            "DriverSession 还没有实现；需要签名驱动 + OS 通道".to_string(),
        ))
    }
}

/// 当前唯一实现：只报告“需要签名”，不打开任何设备。
#[derive(Debug, Default, Clone, Copy)]
pub struct ShellChannel;

impl ShellChannel {
    pub const fn new() -> Self {
        Self
    }
}

impl DriverChannel for ShellChannel {
    fn probe(&self) -> Result<DriverInfo, DriverError> {
        Err(DriverError::SignatureRequired(SIGNATURE_REQUIRED.to_string()))
    }

    fn open(&self, _image: &SignedImage) -> Result<DriverSession, DriverError> {
        Err(DriverError::SignatureRequired(SIGNATURE_REQUIRED.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_signature_is_rejected() {
        let err = SignedImage::new("driver.sys", "test", [0u8; 32], Vec::new())
            .expect_err("空签名必须拒绝");
        assert!(matches!(err, DriverError::SignatureRequired(_)));
    }

    #[test]
    fn shell_probe_requires_signature() {
        let err = ShellChannel::new().probe().expect_err("壳子不应报告可用");
        assert!(matches!(err, DriverError::SignatureRequired(_)));
    }

    #[test]
    fn shell_open_requires_signature_even_with_metadata() {
        let image = SignedImage::new("driver.sys", "test", [1u8; 32], vec![1, 2, 3])
            .expect("非空签名元数据可构造");
        let err = ShellChannel::new()
            .open(&image)
            .expect_err("壳子不应打开会话");
        assert!(matches!(err, DriverError::SignatureRequired(_)));
    }
}
