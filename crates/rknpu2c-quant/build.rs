// SPDX-License-Identifier: AGPL-3.0-only
fn main() {
    // Generate strongly-typed Rust ONNX protobuf parser from proto/onnx.proto
    prost_build::compile_protos(&["proto/onnx.proto"], &["proto"])
        .expect("Failed to compile proto/onnx.proto");
    println!("cargo:rerun-if-changed=proto/onnx.proto");
}
